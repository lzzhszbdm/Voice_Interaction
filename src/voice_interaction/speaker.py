"""In-process anonymous speaker identification."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic_ns
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from voice_interaction.events import SpeechSegment


Embedding = NDArray[np.float32]
_MAX_SUPPORTED_SPEAKERS = 4
_SPEAKER_LABELS = ("Speaker A", "Speaker B", "Speaker C", "Speaker D")


def _validate_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1")
    result = float(value)
    if not isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1")
    return result


def _coerce_embedding(value: object) -> Embedding:
    try:
        embedding = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("embedding must be a finite one-dimensional array") from error
    if embedding.ndim != 1 or embedding.size == 0:
        raise ValueError("embedding must be a finite one-dimensional array")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding must be a finite one-dimensional array")
    if float(np.linalg.norm(embedding)) == 0.0:
        raise ValueError("embedding must not be a zero vector")
    return embedding.copy()


def _cosine_similarity(first: Embedding, second: Embedding) -> float:
    if first.shape != second.shape:
        return -1.0
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return -1.0
    return float(np.dot(first, second) / denominator)


@dataclass(frozen=True, slots=True)
class SpeakerAttribution:
    """The anonymous speaker assigned to one completed speech segment."""

    speaker_id: str
    display_name: str
    confidence: float
    is_new_speaker: bool

    def __post_init__(self) -> None:
        if not isinstance(self.speaker_id, str) or not self.speaker_id.strip():
            raise ValueError("speaker_id must be nonblank")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("display_name must be nonblank")
        _validate_probability(self.confidence, "confidence")
        if not isinstance(self.is_new_speaker, bool):
            raise ValueError("is_new_speaker must be a boolean")


@dataclass(slots=True)
class SpeakerProfile:
    """An in-memory speaker prototype for the current process."""

    speaker_id: str
    display_name: str
    embedding_centroid: Embedding
    sample_count: int
    first_seen_turn_id: str
    last_seen_turn_id: str


@dataclass(slots=True)
class _SpeakerCandidate:
    """A possible new speaker awaiting a second confirming segment."""

    embedding_centroid: Embedding
    sample_count: int
    first_seen_turn_id: str
    last_seen_turn_id: str


class SpeakerResolver(Protocol):
    """Identify the anonymous speaker for one completed speech segment."""

    async def warmup(self) -> None:
        """Load model resources before the first user turn."""

    async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
        """Return an attribution, or ``unknown`` when confidence is insufficient."""

    async def aclose(self) -> None:
        """Release model resources owned by the resolver."""


class SpeakerDirectory:
    """Match embeddings to at most four anonymous in-process speakers."""

    def __init__(
        self,
        *,
        max_speakers: int = _MAX_SUPPORTED_SPEAKERS,
        match_threshold: float = 0.72,
        new_speaker_confirmations: int = 2,
    ) -> None:
        if (
            isinstance(max_speakers, bool)
            or not isinstance(max_speakers, int)
            or not 1 <= max_speakers <= _MAX_SUPPORTED_SPEAKERS
        ):
            raise ValueError("max_speakers must be an integer between 1 and 4")
        if (
            isinstance(new_speaker_confirmations, bool)
            or not isinstance(new_speaker_confirmations, int)
            or not 2 <= new_speaker_confirmations <= 3
        ):
            raise ValueError("new_speaker_confirmations must be an integer between 2 and 3")
        self._max_speakers = max_speakers
        self._match_threshold = _validate_probability(
            match_threshold, "match_threshold"
        )
        self._new_speaker_confirmations = new_speaker_confirmations
        self._profiles: list[SpeakerProfile] = []
        self._candidates: list[_SpeakerCandidate] = []

    @property
    def participant_count(self) -> int:
        return len(self._profiles)

    @property
    def new_speaker_confirmations(self) -> int:
        """Return the number of segments required to confirm a new speaker."""
        return self._new_speaker_confirmations

    def participants(self) -> list[SpeakerProfile]:
        """Return detached profiles so callers cannot mutate directory state."""
        return [
            SpeakerProfile(
                speaker_id=profile.speaker_id,
                display_name=profile.display_name,
                embedding_centroid=profile.embedding_centroid.copy(),
                sample_count=profile.sample_count,
                first_seen_turn_id=profile.first_seen_turn_id,
                last_seen_turn_id=profile.last_seen_turn_id,
            )
            for profile in self._profiles
        ]

    def identify_or_create(
        self,
        embedding: object,
        *,
        turn_id: str = "unknown-turn",
        confidence: float = 1.0,
    ) -> SpeakerAttribution:
        """Match an embedding or create the next anonymous speaker label."""
        vector = _coerce_embedding(embedding)
        confidence = _validate_probability(confidence, "confidence")
        if not isinstance(turn_id, str) or not turn_id.strip():
            raise ValueError("turn_id must be nonblank")

        best_profile: SpeakerProfile | None = None
        best_similarity = -1.0
        for profile in self._profiles:
            similarity = _cosine_similarity(vector, profile.embedding_centroid)
            if similarity > best_similarity:
                best_profile = profile
                best_similarity = similarity

        if best_profile is not None and best_similarity >= self._match_threshold:
            if confidence >= self._match_threshold:
                best_profile.embedding_centroid = (
                    best_profile.embedding_centroid * 0.8 + vector * 0.2
                ).astype(np.float32)
                best_profile.sample_count += 1
            best_profile.last_seen_turn_id = turn_id
            return SpeakerAttribution(
                speaker_id=best_profile.speaker_id,
                display_name=best_profile.display_name,
                confidence=min(best_similarity, confidence),
                is_new_speaker=False,
            )

        if confidence < self._match_threshold:
            return _unknown_attribution()

        best_candidate: _SpeakerCandidate | None = None
        best_candidate_similarity = -1.0
        for candidate in self._candidates:
            similarity = _cosine_similarity(vector, candidate.embedding_centroid)
            if similarity > best_candidate_similarity:
                best_candidate = candidate
                best_candidate_similarity = similarity

        if (
            best_candidate is not None
            and best_candidate_similarity >= self._match_threshold
        ):
            best_candidate.embedding_centroid = (
                best_candidate.embedding_centroid * 0.8 + vector * 0.2
            ).astype(np.float32)
            best_candidate.sample_count += 1
            best_candidate.last_seen_turn_id = turn_id
            if best_candidate.sample_count < self._new_speaker_confirmations:
                return _unknown_attribution()
            if len(self._profiles) >= self._max_speakers:
                return _unknown_attribution()

            self._candidates.remove(best_candidate)
            return self._create_profile(
                best_candidate.embedding_centroid,
                turn_id=turn_id,
                confidence=min(best_candidate_similarity, confidence),
                sample_count=best_candidate.sample_count,
                first_seen_turn_id=best_candidate.first_seen_turn_id,
            )

        if len(self._profiles) == 0:
            return self._create_profile(
                vector,
                turn_id=turn_id,
                confidence=confidence,
                sample_count=1,
                first_seen_turn_id=turn_id,
            )

        if len(self._profiles) + len(self._candidates) >= self._max_speakers:
            return _unknown_attribution()

        self._candidates.append(
            _SpeakerCandidate(
                embedding_centroid=vector,
                sample_count=1,
                first_seen_turn_id=turn_id,
                last_seen_turn_id=turn_id,
            )
        )
        return _unknown_attribution()

    def _create_profile(
        self,
        embedding: Embedding,
        *,
        turn_id: str,
        confidence: float,
        sample_count: int,
        first_seen_turn_id: str,
    ) -> SpeakerAttribution:
        index = len(self._profiles)
        profile = SpeakerProfile(
            speaker_id=f"speaker-{index}",
            display_name=_SPEAKER_LABELS[index],
            embedding_centroid=embedding.copy(),
            sample_count=sample_count,
            first_seen_turn_id=first_seen_turn_id,
            last_seen_turn_id=turn_id,
        )
        self._profiles.append(profile)
        return SpeakerAttribution(
            speaker_id=profile.speaker_id,
            display_name=profile.display_name,
            confidence=confidence,
            is_new_speaker=True,
        )

    def rollback(self, attribution: SpeakerAttribution) -> None:
        """Remove a speaker created by a turn that never completed."""
        if not attribution.is_new_speaker or attribution.speaker_id == "unknown":
            return
        for index, profile in enumerate(self._profiles):
            if (
                profile.speaker_id == attribution.speaker_id
                and profile.sample_count == 1
                and profile.first_seen_turn_id == profile.last_seen_turn_id
            ):
                self._profiles.pop(index)
                return

    def clear(self) -> None:
        """Forget all speaker identities for this process."""
        self._profiles.clear()
        self._candidates.clear()


def _unknown_attribution() -> SpeakerAttribution:
    return SpeakerAttribution(
        speaker_id="unknown",
        display_name="Unknown speaker",
        confidence=0.0,
        is_new_speaker=False,
    )


class EcapaSpeakerResolver:
    """Resolve speakers with a local SpeechBrain ECAPA-TDNN encoder.

    The model is loaded lazily so importing the voice MVP and running with
    ``VOICE_SPEAKER_ENABLED=false`` does not require the optional ML stack.
    Tests and downstream integrations may inject a model exposing
    ``embed(samples, sample_rate)``.
    """

    def __init__(
        self,
        *,
        directory: SpeakerDirectory,
        model: Any | None = None,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        model_dir: Path = Path("models/speaker/ecapa-voxceleb"),
        hf_home: Path = Path("models/huggingface"),
        device: str = "cpu",
        min_speech_ms: int = 800,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        if isinstance(min_speech_ms, bool) or not isinstance(min_speech_ms, int) or min_speech_ms < 1:
            raise ValueError("min_speech_ms must be a positive integer")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be nonblank")
        self.directory = directory
        self._model = model
        self._model_source = model_source
        self._model_dir = model_dir
        self._hf_home = hf_home
        self._device = device
        self._min_speech_ms = min_speech_ms
        self._clock = clock
        self._load_lock = asyncio.Lock()

    async def warmup(self) -> None:
        """Load the encoder before live capture starts."""
        await self._get_model()

    async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
        """Extract one embedding off the event loop and match it in memory."""
        duration_ms = speech.samples.size / speech.sample_rate * 1_000
        if duration_ms < self._min_speech_ms or self._is_quiet(speech):
            return _unknown_attribution()
        try:
            model = await self._get_model()
            embedding = await asyncio.to_thread(
                self._extract_embedding,
                model,
                speech,
            )
            return self.directory.identify_or_create(
                embedding,
                turn_id=speech.turn_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return _unknown_attribution()

    async def aclose(self) -> None:
        """Release resources held by an injected or loaded encoder if supported."""
        close = getattr(self._model, "close", None)
        if callable(close):
            result = close()
            if hasattr(result, "__await__"):
                await result

    async def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load_model)
        return self._model

    def _load_model(self) -> Any:
        self._hf_home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self._hf_home))
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self._model_dir.mkdir(parents=True, exist_ok=True)
        self._remove_stale_model_links()
        return EncoderClassifier.from_hparams(
            source=self._model_source,
            savedir=str(self._model_dir),
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": self._device},
        )

    def _remove_stale_model_links(self) -> None:
        """Remove broken Windows links left by an interrupted model fetch."""
        for path in self._model_dir.iterdir():
            if not path.is_symlink():
                continue
            try:
                target_exists = path.exists()
            except OSError:
                target_exists = False
            if not target_exists:
                path.unlink()

    @staticmethod
    def _extract_embedding(model: Any, speech: SpeechSegment) -> Embedding:
        embed = getattr(model, "embed", None)
        if callable(embed):
            return _coerce_embedding(embed(speech.samples, speech.sample_rate))

        import torch

        audio = torch.from_numpy(speech.samples.copy()).float().unsqueeze(0)
        with torch.no_grad():
            output = model.encode_batch(audio)
        if hasattr(output, "detach"):
            output = output.detach().cpu().numpy()
        return _coerce_embedding(np.squeeze(np.asarray(output)))

    @staticmethod
    def _is_quiet(speech: SpeechSegment) -> bool:
        return float(np.sqrt(np.mean(np.square(speech.samples)))) < 0.01


__all__ = [
    "EcapaSpeakerResolver",
    "SpeakerAttribution",
    "SpeakerDirectory",
    "SpeakerProfile",
    "SpeakerResolver",
]
