from __future__ import annotations

import json

import pytest

from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics


def test_eou_to_first_audio_latency_is_recorded_in_milliseconds() -> None:
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("last_voice_ns", 1_000_000_000)
    metrics.mark("playback_started_ns", 1_835_000_000)

    assert metrics.eou_to_first_audio_ms == 835.0


def test_missing_elapsed_timestamp_returns_none() -> None:
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("last_voice_ns", 1_000_000_000)

    assert metrics.eou_to_first_audio_ms is None


def test_reversed_elapsed_timestamps_are_rejected() -> None:
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("last_voice_ns", 2_000_000_000)
    metrics.mark("playback_started_ns", 1_000_000_000)

    with pytest.raises(ValueError, match="precedes"):
        metrics.eou_to_first_audio_ms


@pytest.mark.parametrize("timestamp_ns", [-1, float("nan"), True])
def test_mark_rejects_invalid_timestamp_metadata(timestamp_ns: object) -> None:
    metrics = TurnMetrics(turn_id="turn-1")

    with pytest.raises(ValueError):
        metrics.mark("last_voice_ns", timestamp_ns)


def test_jsonl_sink_writes_latency_record_as_utf8_json(tmp_path: object) -> None:
    path = tmp_path / "nested" / "turns.jsonl"
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("last_voice_ns", 1_000_000_000)
    metrics.mark("playback_started_ns", 1_835_000_000)

    JsonlMetricsSink(path).write(metrics)

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["eou_to_first_audio_ms"] == 835.0


def test_jsonl_sink_appends_two_valid_utf8_json_lines(tmp_path: object) -> None:
    path = tmp_path / "turns.jsonl"
    sink = JsonlMetricsSink(path)
    first = TurnMetrics(turn_id="turn-1", transcript="你好")
    second = TurnMetrics(turn_id="turn-2", reply_text="hello")

    sink.write(first)
    sink.write(second)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["turn_id"] for line in lines] == ["turn-1", "turn-2"]
    assert json.loads(lines[0])["transcript"] == "你好"
