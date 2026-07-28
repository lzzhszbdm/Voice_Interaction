"""Per-turn latency measurements and structured JSONL recording."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path


def _validate_timestamp(timestamp_ns: object, name: str) -> int:
    """Return a monotonic-clock timestamp after validating its representation."""
    if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, Integral):
        raise ValueError(f"{name} must be an integer")
    if timestamp_ns < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(timestamp_ns)


@dataclass(slots=True)
class TurnMetrics:
    """Structured measurements and non-audio metadata for one interaction turn."""

    turn_id: str
    timestamps_ns: dict[str, int] = field(default_factory=dict)
    transcript: str = ""
    reply_text: str = ""
    error: str | None = None

    def __post_init__(self) -> None:
        self.timestamps_ns = {
            name: _validate_timestamp(timestamp_ns, name)
            for name, timestamp_ns in self.timestamps_ns.items()
        }

    def mark(self, name: str, timestamp_ns: int) -> None:
        """Record a named, non-negative integer monotonic-clock timestamp."""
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
        """Return EOU-to-first-audible-playback latency in milliseconds."""
        return self.elapsed_ms("last_voice_ns", "playback_started_ns")

    def as_record(self) -> dict[str, object]:
        """Return the JSON-safe per-turn record written to metrics logs."""
        record = asdict(self)
        record["eou_to_first_audio_ms"] = self.eou_to_first_audio_ms
        return record


class JsonlMetricsSink:
    """Append non-audio per-turn metrics records to a UTF-8 JSON Lines file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, metrics: TurnMetrics) -> None:
        """Append one metrics record without recording raw audio or credentials."""
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            json.dump(metrics.as_record(), stream, ensure_ascii=False)
            stream.write("\n")
