"""Summarize per-stage voice latency from turn JSONL records."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import median


DEFAULT_GROUP_BY = ("experiment", "asr_provider", "llm_model", "tts_provider")
STAGES = {
    "vad_tail_ms": ("last_voice_ns", "endpoint_detected_ns"),
    "asr_endpoint_to_final_callback_ms": (
        "endpoint_detected_ns",
        "asr_final_callback_ns",
    ),
    "speaker_endpoint_to_completed_ms": (
        "endpoint_detected_ns",
        "speaker_identification_completed_ns",
    ),
    "speaker_identification_ms": (
        "speaker_identification_started_ns",
        "speaker_identification_completed_ns",
    ),
    "asr_endpoint_to_stage_complete_ms": (
        "endpoint_detected_ns",
        ("asr_stage_complete_ns", "asr_final_ns"),
    ),
    "asr_endpoint_to_final_ms": ("endpoint_detected_ns", "asr_final_ns"),
    "llm_request_to_first_token_ms": (
        ("llm_request_started_ns", "llm_request_ns"),
        "llm_first_token_ns",
    ),
    "tts_request_to_first_audio_ms": (
        "tts_request_started_ns",
        "tts_first_audio_ns",
    ),
    "eou_to_playback_queue_ms": ("last_voice_ns", "playback_queue_first_write_ns"),
    "eou_to_playback_device_ms": ("last_voice_ns", "playback_device_started_ns"),
    "eou_to_first_audio_ms": (
        "last_voice_ns",
        ("playback_device_started_ns", "playback_queue_first_write_ns", "playback_started_ns"),
    ),
}


def _timestamp(record: Mapping[str, object], name: str) -> int | None:
    timestamps = record.get("timestamps_ns")
    if not isinstance(timestamps, Mapping):
        return None
    value = timestamps.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _first_timestamp(record: Mapping[str, object], names: object) -> int | None:
    if isinstance(names, str):
        return _timestamp(record, names)
    if isinstance(names, tuple):
        for name in names:
            if isinstance(name, str):
                value = _timestamp(record, name)
                if value is not None:
                    return value
    return None


def stage_latency_ms(record: Mapping[str, object], definition: object) -> float | None:
    if not isinstance(definition, tuple) or len(definition) != 2:
        return None
    start = _first_timestamp(record, definition[0])
    end = _first_timestamp(record, definition[1])
    if start is None or end is None or end < start:
        return None
    value = (end - start) / 1_000_000
    return value if math.isfinite(value) else None


def read_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number} is not a JSON object")
            records.append(record)
    return records


def _percentile(values: list[float], percentile: float) -> float:
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _metadata_value(record: Mapping[str, object], name: str) -> str:
    metadata = record.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get(name) is not None:
        return str(metadata[name])
    if record.get(name) is not None:
        return str(record[name])
    return "<missing>"


def summarize_records(
    records: Iterable[Mapping[str, object]],
    group_by: tuple[str, ...] = DEFAULT_GROUP_BY,
) -> dict[tuple[str, ...], dict[str, object]]:
    grouped: dict[tuple[str, ...], list[Mapping[str, object]]] = defaultdict(list)
    for record in records:
        key = tuple(_metadata_value(record, name) for name in group_by)
        grouped[key].append(record)

    summaries: dict[tuple[str, ...], dict[str, object]] = {}
    for key, group in grouped.items():
        successful = sum(1 for record in group if not record.get("error"))
        stages: dict[str, dict[str, float | int | None]] = {}
        for stage_name, definition in STAGES.items():
            values = [
                value
                for record in group
                if (value := stage_latency_ms(record, definition)) is not None
                and not record.get("error")
            ]
            stages[stage_name] = {
                "samples": len(values),
                "p50_ms": _percentile(values, 50) if values else None,
                "p90_ms": _percentile(values, 90) if values else None,
                "p95_ms": _percentile(values, 95) if values else None,
            }
        summaries[key] = {
            "group": dict(zip(group_by, key)),
            "turns": len(group),
            "successful_turns": successful,
            "failure_rate": (len(group) - successful) / len(group),
            "stages": stages,
        }
    return summaries


def _format(value: object) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="JSONL metrics path")
    parser.add_argument("--path", dest="path_option", type=Path)
    parser.add_argument(
        "--group-by",
        default=",".join(DEFAULT_GROUP_BY),
        help="Comma-separated metadata fields used to group records",
    )
    args = parser.parse_args(argv)
    path = args.path_option or args.path
    if path is None:
        parser.error("a JSONL path is required")
    group_by = tuple(name.strip() for name in args.group_by.split(",") if name.strip())
    if not group_by:
        parser.error("--group-by must contain at least one field")

    records = read_records(path)
    if not records:
        print("No records found.", file=sys.stderr)
        return 2
    summaries = summarize_records(records, group_by)
    print(f"records={len(records)} groups={len(summaries)}")
    for summary in summaries.values():
        group = summary["group"]
        assert isinstance(group, dict)
        label = ",".join(f"{name}={group[name]}" for name in group_by)
        print(
            f"[{label}] turns={summary['turns']} "
            f"failure_rate={summary['failure_rate']:.3f}"
        )
        stages = summary["stages"]
        assert isinstance(stages, dict)
        for name, values in stages.items():
            assert isinstance(values, dict)
            print(
                f"  {name}: samples={values['samples']} "
                f"p50_ms={_format(values['p50_ms'])} "
                f"p90_ms={_format(values['p90_ms'])} "
                f"p95_ms={_format(values['p95_ms'])}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
