from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import pytest

from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics


def _load_summary_module() -> ModuleType:
    script_path = Path(__file__).parents[1] / "scripts" / "summarize_metrics.py"
    spec = importlib.util.spec_from_file_location("summarize_metrics", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TurnMetrics(turn_id=" "),
        lambda: TurnMetrics(turn_id="turn-1", transcript=1),
        lambda: TurnMetrics(turn_id="turn-1", reply_text=1),
        lambda: TurnMetrics(turn_id="turn-1", error=1),
    ],
)
def test_turn_metrics_rejects_invalid_text_metadata(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize("name", ["", " ", 1])
def test_mark_rejects_invalid_timestamp_name(name: object) -> None:
    metrics = TurnMetrics(turn_id="turn-1")

    with pytest.raises(ValueError):
        metrics.mark(name, 1)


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


def test_jsonl_sink_keeps_existing_file_unchanged_when_record_cannot_serialize(
    tmp_path: Path,
) -> None:
    path = tmp_path / "turns.jsonl"
    original_bytes = b'{"turn_id":"existing"}\n'
    path.write_bytes(original_bytes)
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.timestamps_ns["unserializable"] = object()  # type: ignore[assignment]

    with pytest.raises(TypeError):
        JsonlMetricsSink(path).write(metrics)

    assert path.read_bytes() == original_bytes


def test_jsonl_sink_keeps_existing_file_unchanged_when_record_cannot_encode(
    tmp_path: Path,
) -> None:
    path = tmp_path / "turns.jsonl"
    original_bytes = b'{"turn_id":"existing"}\n'
    path.write_bytes(original_bytes)
    metrics = TurnMetrics(turn_id="turn-1", transcript="\ud800")

    with pytest.raises(UnicodeEncodeError):
        JsonlMetricsSink(path).write(metrics)

    assert path.read_bytes() == original_bytes


def test_jsonl_sink_preserves_valid_json_lines_under_threaded_writes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "turns.jsonl"
    sink = JsonlMetricsSink(path)

    def write_turn(index: int) -> None:
        sink.write(TurnMetrics(turn_id=f"turn-{index}"))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write_turn, range(40)))

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 40
    assert {record["turn_id"] for record in records} == {f"turn-{index}" for index in range(40)}


def test_summary_filters_to_finite_nonnegative_successful_latencies() -> None:
    summary_metrics = _load_summary_module()

    values = summary_metrics.successful_eou_latencies(
        [
            {"error": None, "eou_to_first_audio_ms": 0},
            {"error": None, "eou_to_first_audio_ms": 12.5},
            {"error": "timeout", "eou_to_first_audio_ms": 10},
            {"error": None, "eou_to_first_audio_ms": None},
            {"error": None, "eou_to_first_audio_ms": True},
            {"error": None, "eou_to_first_audio_ms": -1},
            {"error": None, "eou_to_first_audio_ms": math.nan},
            {"error": None, "eou_to_first_audio_ms": math.inf},
            {"error": None, "eou_to_first_audio_ms": "10"},
        ]
    )

    assert values == [0.0, 12.5]


def test_summary_exits_clearly_without_valid_latencies(tmp_path: Path) -> None:
    path = tmp_path / "turns.jsonl"
    path.write_text(
        json.dumps({"error": None, "eou_to_first_audio_ms": -1}) + "\n",
        encoding="utf-8",
    )
    script_path = Path(__file__).parents[1] / "scripts" / "summarize_metrics.py"

    result = subprocess.run(
        [sys.executable, str(script_path), str(path)],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode != 0
    assert "No successful records with eou_to_first_audio_ms were found." in result.stderr
