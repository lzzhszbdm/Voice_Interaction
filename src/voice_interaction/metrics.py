"""Per-turn latency measurements and structured JSONL recording."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from threading import Lock


_PATH_LOCKS: dict[Path, Lock] = {}
_PATH_LOCKS_GUARD = Lock()


def _lock_for_path(path: Path) -> Lock:
    """Return the single-process lock shared by all sinks for *path*."""
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(path)
        if lock is None:
            lock = Lock()
            _PATH_LOCKS[path] = lock
        return lock


def _validate_timestamp(timestamp_ns: object, name: str) -> int:
    """Return a monotonic-clock timestamp after validating its representation."""
    if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, Integral):
        raise ValueError(f"{name} must be an integer")
    if timestamp_ns < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(timestamp_ns)


def _validate_nonblank_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


@dataclass(slots=True)
class TurnMetrics:
    """Structured measurements and non-audio metadata for one interaction turn."""

    turn_id: str
    timestamps_ns: dict[str, int] = field(default_factory=dict)
    transcript: str = ""
    reply_text: str = ""
    error: str | None = None
    failure_stage: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_nonblank_string(self.turn_id, "turn_id")
        if not isinstance(self.transcript, str):
            raise ValueError("transcript must be a string")
        if not isinstance(self.reply_text, str):
            raise ValueError("reply_text must be a string")
        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("error must be a string or None")
        if self.failure_stage is not None and not isinstance(self.failure_stage, str):
            raise ValueError("failure_stage must be a string or None")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dictionary")
        self.timestamps_ns = {
            _validate_nonblank_string(name, "timestamp name"): _validate_timestamp(
                timestamp_ns, name
            )
            for name, timestamp_ns in self.timestamps_ns.items()
        }

    def mark(self, name: str, timestamp_ns: int) -> None:
        """Record a named, non-negative integer monotonic-clock timestamp."""
        name = _validate_nonblank_string(name, "timestamp name")
        self.timestamps_ns[name] = _validate_timestamp(timestamp_ns, name)

    def elapsed_ms(self, start: str, end: str) -> float | None:
        """Return elapsed milliseconds, or ``None`` when either mark is absent."""
        start_ns = self.timestamps_ns.get(start)
        end_ns = self.timestamps_ns.get(end)
        if start_ns is None or end_ns is None:
            return None
        if end_ns < start_ns:
            raise ValueError(f"{end} precedes {start}")
        return round((end_ns - start_ns) / 1_000_000, 3)

    @property
    def eou_to_first_audio_ms(self) -> float | None:
        """Return the best available EOU-to-playback-start latency."""
        if "playback_device_started_ns" in self.timestamps_ns:
            return self.elapsed_ms("last_voice_ns", "playback_device_started_ns")
        return self.elapsed_ms("last_voice_ns", "playback_started_ns")

    @property
    def tts_request_to_first_audio_ms(self) -> float | None:
        """Return TTS request-to-first-available-audio latency."""
        return self.elapsed_ms("tts_request_started_ns", "tts_first_audio_ns")

    @property
    def tts_request_to_complete_ms(self) -> float | None:
        """Return TTS request-to-complete latency."""
        return self.elapsed_ms("tts_request_started_ns", "tts_completed_ns")

    @property
    def asr_endpoint_to_final_ms(self) -> float | None:
        """Compatibility alias for the complete ASR-stage latency."""
        return self.asr_endpoint_to_stage_complete_ms

    @property
    def asr_endpoint_to_final_callback_ms(self) -> float | None:
        """Return endpoint-to-cloud-ASR-final-callback latency."""
        return self.elapsed_ms("endpoint_detected_ns", "asr_final_callback_ns")

    @property
    def speaker_endpoint_to_completed_ms(self) -> float | None:
        """Return endpoint-to-speaker-identification-completed latency."""
        return self.elapsed_ms(
            "endpoint_detected_ns", "speaker_identification_completed_ns"
        )

    @property
    def speaker_identification_ms(self) -> float | None:
        """Return the speaker model's own identification duration."""
        return self.elapsed_ms(
            "speaker_identification_started_ns",
            "speaker_identification_completed_ns",
        )

    @property
    def asr_endpoint_to_stage_complete_ms(self) -> float | None:
        """Return endpoint-to-complete-ASR-stage latency."""
        end = (
            "asr_stage_complete_ns"
            if "asr_stage_complete_ns" in self.timestamps_ns
            else "asr_final_ns"
        )
        return self.elapsed_ms("endpoint_detected_ns", end)

    @property
    def llm_request_to_first_token_ms(self) -> float | None:
        start = (
            "llm_request_started_ns"
            if "llm_request_started_ns" in self.timestamps_ns
            else "llm_request_ns"
        )
        return self.elapsed_ms(start, "llm_first_token_ns")

    @property
    def eou_to_playback_queue_ms(self) -> float | None:
        """Return EOU-to-first-playback-queue-write latency."""
        return self.elapsed_ms("last_voice_ns", "playback_queue_first_write_ns")

    @property
    def eou_to_playback_device_ms(self) -> float | None:
        """Return EOU-to-first-device-callback latency."""
        return self.elapsed_ms("last_voice_ns", "playback_device_started_ns")

    def as_record(self) -> dict[str, object]:
        """Return the JSON-safe per-turn record written to metrics logs."""
        record = asdict(self)
        record["eou_to_first_audio_ms"] = self.eou_to_first_audio_ms
        record["asr_endpoint_to_final_ms"] = self.asr_endpoint_to_final_ms
        record["asr_endpoint_to_final_callback_ms"] = (
            self.asr_endpoint_to_final_callback_ms
        )
        record["speaker_endpoint_to_completed_ms"] = (
            self.speaker_endpoint_to_completed_ms
        )
        record["speaker_identification_ms"] = self.speaker_identification_ms
        record["asr_endpoint_to_stage_complete_ms"] = (
            self.asr_endpoint_to_stage_complete_ms
        )
        record["tts_request_to_first_audio_ms"] = self.tts_request_to_first_audio_ms
        record["tts_request_to_complete_ms"] = self.tts_request_to_complete_ms
        record["eou_to_playback_queue_ms"] = self.eou_to_playback_queue_ms
        record["eou_to_playback_device_ms"] = self.eou_to_playback_device_ms
        return record


class JsonlMetricsSink:
    """Thread-safe, single-process JSONL appender for non-audio turn metrics."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for_path(self.path)

    def write(self, metrics: TurnMetrics) -> None:
        """Atomically append one JSON line within this process.

        Record construction and encoding happen before the file is opened, so a
        serialization failure cannot leave a partial line behind. The lock only
        coordinates threads in this process; it is not a cross-process lock.
        """
        encoded_record = json.dumps(metrics.as_record(), ensure_ascii=False).encode("utf-8")
        with self._lock:
            with self.path.open("ab") as stream:
                stream.write(encoded_record + b"\n")
