from __future__ import annotations

import asyncio
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from voice_interaction.events import SpeechSegment
from voice_interaction.speaker import (
    EcapaSpeakerResolver,
    SpeakerDirectory,
    SpeakerResolver,
)


def _embedding(*values: float) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _speech(*, duration_ms: int = 1_000, amplitude: float = 0.2) -> SpeechSegment:
    sample_rate = 16_000
    samples = np.full(
        int(sample_rate * duration_ms / 1_000),
        amplitude,
        dtype=np.float32,
    )
    return SpeechSegment(
        turn_id="turn-1",
        samples=samples,
        sample_rate=sample_rate,
        speech_started_ns=0,
        last_voice_ns=duration_ms * 1_000_000 - 1,
        endpoint_detected_ns=duration_ms * 1_000_000,
    )


def test_directory_assigns_stable_anonymous_labels_and_caps_participants() -> None:
    directory = SpeakerDirectory(max_speakers=4, match_threshold=0.72)

    first = directory.identify_or_create(_embedding(1, 0, 0), turn_id="turn-1")
    same = directory.identify_or_create(_embedding(0.99, 0.01, 0), turn_id="turn-2")
    directory.identify_or_create(_embedding(0, 1, 0), turn_id="turn-3")
    second = directory.identify_or_create(_embedding(0, 1, 0), turn_id="turn-4")
    directory.identify_or_create(_embedding(0, 0, 1), turn_id="turn-5")
    third = directory.identify_or_create(_embedding(0, 0, 1), turn_id="turn-6")
    directory.identify_or_create(_embedding(-1, 0, 0), turn_id="turn-7")
    fourth = directory.identify_or_create(_embedding(-1, 0, 0), turn_id="turn-8")
    unknown = directory.identify_or_create(_embedding(0, -1, 0), turn_id="turn-9")

    assert (first.speaker_id, first.display_name, first.is_new_speaker) == (
        "speaker-0",
        "Speaker A",
        True,
    )
    assert (same.speaker_id, same.display_name, same.is_new_speaker) == (
        "speaker-0",
        "Speaker A",
        False,
    )
    assert [speaker.display_name for speaker in directory.participants()] == [
        "Speaker A",
        "Speaker B",
        "Speaker C",
        "Speaker D",
    ]
    assert directory.participant_count == 4
    assert unknown.speaker_id == "unknown"
    assert unknown.display_name == "Unknown speaker"
    assert unknown.is_new_speaker is False


def test_directory_updates_only_a_matched_profile_centroid() -> None:
    directory = SpeakerDirectory(max_speakers=2, match_threshold=0.72)
    directory.identify_or_create(_embedding(1, 0), turn_id="turn-1")

    result = directory.identify_or_create(
        _embedding(0.8, 0.6),
        turn_id="turn-2",
        confidence=0.95,
    )

    assert result.speaker_id == "speaker-0"
    profile = directory.participants()[0]
    np.testing.assert_allclose(profile.embedding_centroid, _embedding(0.96, 0.12))
    assert profile.sample_count == 2
    assert profile.first_seen_turn_id == "turn-1"
    assert profile.last_seen_turn_id == "turn-2"


def test_directory_requires_confirmation_before_creating_another_speaker() -> None:
    directory = SpeakerDirectory(max_speakers=2, match_threshold=0.72)

    first = directory.identify_or_create(_embedding(1, 0), turn_id="turn-1")
    first_candidate = directory.identify_or_create(
        _embedding(0, 1), turn_id="turn-2"
    )
    confirmed = directory.identify_or_create(_embedding(0, 1), turn_id="turn-3")

    assert first.speaker_id == "speaker-0"
    assert first_candidate.speaker_id == "unknown"
    assert confirmed.speaker_id == "speaker-1"
    assert confirmed.is_new_speaker is True
    assert directory.participant_count == 2


def test_directory_does_not_update_profile_for_low_confidence_match() -> None:
    directory = SpeakerDirectory(max_speakers=2, match_threshold=0.72)
    directory.identify_or_create(_embedding(1, 0), turn_id="turn-1")

    result = directory.identify_or_create(
        _embedding(0.99, 0.01),
        turn_id="turn-2",
        confidence=0.5,
    )

    assert result.speaker_id == "speaker-0"
    profile = directory.participants()[0]
    np.testing.assert_array_equal(profile.embedding_centroid, _embedding(1, 0))
    assert profile.sample_count == 1


def test_directory_can_roll_back_only_a_new_speaker() -> None:
    directory = SpeakerDirectory(max_speakers=2, match_threshold=0.72)
    created = directory.identify_or_create(_embedding(1, 0), turn_id="turn-1")
    directory.rollback(created)

    assert directory.participant_count == 0
    assert directory.participants() == []


def test_directory_rejects_invalid_embeddings() -> None:
    directory = SpeakerDirectory()

    with pytest.raises(ValueError, match="embedding"):
        directory.identify_or_create(np.zeros((2, 2), dtype=np.float32))


def test_ecapa_resolver_returns_unknown_for_short_segments_without_model() -> None:
    resolver = EcapaSpeakerResolver(
        directory=SpeakerDirectory(),
        model=object(),
        min_speech_ms=800,
    )

    result = asyncio.run(resolver.identify(_speech(duration_ms=799)))

    assert result.speaker_id == "unknown"
    assert result.is_new_speaker is False


def test_ecapa_resolver_extracts_embedding_without_blocking_contract() -> None:
    class FakeModel:
        def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
            assert sample_rate == 16_000
            assert samples.ndim == 1
            return _embedding(1, 0)

    resolver = EcapaSpeakerResolver(
        directory=SpeakerDirectory(),
        model=FakeModel(),
        min_speech_ms=800,
    )

    result = asyncio.run(resolver.identify(_speech()))

    assert result.speaker_id == "speaker-0"
    assert result.display_name == "Speaker A"
    assert result.confidence == 1.0


def test_ecapa_resolver_warmup_loads_model_once() -> None:
    calls = 0

    def load_model() -> object:
        nonlocal calls
        calls += 1
        return object()

    resolver = EcapaSpeakerResolver(
        directory=SpeakerDirectory(),
        model_dir=Path("models/speaker/ecapa-test"),
    )
    resolver._load_model = load_model  # type: ignore[method-assign]

    async def run() -> None:
        await asyncio.gather(resolver.warmup(), resolver.warmup())

    asyncio.run(run())

    assert calls == 1


def test_ecapa_resolver_flattens_speechbrain_batch_embedding() -> None:
    class FakeModel:
        def encode_batch(self, samples: object) -> np.ndarray:
            assert getattr(samples, "shape", ()) == (1, 16_000)
            return np.asarray([[[1.0, 0.0]]], dtype=np.float32)

    resolver = EcapaSpeakerResolver(
        directory=SpeakerDirectory(),
        model=FakeModel(),
        min_speech_ms=800,
    )

    result = asyncio.run(resolver.identify(_speech()))

    assert result.speaker_id == "speaker-0"
    assert result.display_name == "Speaker A"
    assert result.confidence == 1.0


def test_ecapa_loader_uses_copy_strategy_for_model_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    calls: dict[str, object] = {}

    class LocalStrategy:
        COPY = object()

    class FakeEncoderClassifier:
        @classmethod
        def from_hparams(cls, **kwargs: object) -> object:
            calls.update(kwargs)
            return object()

    speechbrain = types.ModuleType("speechbrain")
    inference = types.ModuleType("speechbrain.inference")
    speaker = types.ModuleType("speechbrain.inference.speaker")
    speaker.EncoderClassifier = FakeEncoderClassifier
    fetching = types.ModuleType("speechbrain.utils.fetching")
    fetching.LocalStrategy = LocalStrategy
    monkeypatch.setitem(sys.modules, "speechbrain", speechbrain)
    monkeypatch.setitem(sys.modules, "speechbrain.inference", inference)
    monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", speaker)
    monkeypatch.setitem(sys.modules, "speechbrain.utils", types.ModuleType("speechbrain.utils"))
    monkeypatch.setitem(sys.modules, "speechbrain.utils.fetching", fetching)

    resolver = EcapaSpeakerResolver(
        directory=SpeakerDirectory(),
        model_dir=Path("models/speaker/ecapa-test"),
        hf_home=Path("models/huggingface"),
    )

    resolver._load_model()

    assert calls["local_strategy"] is LocalStrategy.COPY
    assert os.environ["HF_HOME"] == "models\\huggingface"


def test_ecapa_loader_removes_stale_model_links_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    removed: list[str] = []

    class StaleLink:
        name = "hyperparams.yaml"

        def is_symlink(self) -> bool:
            return True

        def exists(self) -> bool:
            raise PermissionError("stale Windows symlink")

        def unlink(self) -> None:
            removed.append(self.name)

    class FakeModelDir:
        def mkdir(self, *, parents: bool, exist_ok: bool) -> None:
            assert parents is True
            assert exist_ok is True

        def iterdir(self) -> list[StaleLink]:
            return [StaleLink()]

    class LocalStrategy:
        COPY = object()

    class FakeEncoderClassifier:
        @classmethod
        def from_hparams(cls, **kwargs: object) -> object:
            return object()

    speechbrain = types.ModuleType("speechbrain")
    inference = types.ModuleType("speechbrain.inference")
    speaker = types.ModuleType("speechbrain.inference.speaker")
    speaker.EncoderClassifier = FakeEncoderClassifier
    fetching = types.ModuleType("speechbrain.utils.fetching")
    fetching.LocalStrategy = LocalStrategy
    monkeypatch.setitem(sys.modules, "speechbrain", speechbrain)
    monkeypatch.setitem(sys.modules, "speechbrain.inference", inference)
    monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", speaker)
    monkeypatch.setitem(sys.modules, "speechbrain.utils", types.ModuleType("speechbrain.utils"))
    monkeypatch.setitem(sys.modules, "speechbrain.utils.fetching", fetching)

    resolver = EcapaSpeakerResolver(
        directory=SpeakerDirectory(),
        model_dir=FakeModelDir(),  # type: ignore[arg-type]
    )

    resolver._load_model()

    assert removed == ["hyperparams.yaml"]


def test_speaker_resolver_protocol_exposes_close() -> None:
    assert hasattr(SpeakerResolver, "identify")
    assert hasattr(SpeakerResolver, "aclose")
