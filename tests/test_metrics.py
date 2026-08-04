from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, BrokenBarrierError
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


def test_records_distinct_tts_and_playback_first_audio_latencies() -> None:
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("last_voice_ns", 1_000_000_000)
    metrics.mark("tts_request_started_ns", 1_100_000_000)
    metrics.mark("tts_first_audio_ns", 1_350_000_000)
    metrics.mark("tts_completed_ns", 1_800_000_000)
    metrics.mark("playback_queue_first_write_ns", 1_360_000_000)
    metrics.mark("playback_device_started_ns", 1_420_000_000)

    assert metrics.tts_request_to_first_audio_ms == 250.0
    assert metrics.tts_request_to_complete_ms == 700.0
    assert metrics.eou_to_playback_queue_ms == 360.0
    assert metrics.eou_to_playback_device_ms == 420.0
    assert metrics.eou_to_first_audio_ms == 420.0

    record = metrics.as_record()
    assert record["tts_request_to_first_audio_ms"] == 250.0
    assert record["eou_to_playback_device_ms"] == 420.0


def test_records_separate_asr_speaker_and_stage_completion_latencies() -> None:
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("endpoint_detected_ns", 1_000_000_000)
    metrics.mark("asr_final_callback_ns", 1_400_000_000)
    metrics.mark("speaker_identification_started_ns", 1_050_000_000)
    metrics.mark("speaker_identification_completed_ns", 1_900_000_000)
    metrics.mark("asr_stage_complete_ns", 2_000_000_000)
    metrics.mark("asr_final_ns", 2_000_000_000)

    assert metrics.asr_endpoint_to_final_callback_ms == 400.0
    assert metrics.speaker_endpoint_to_completed_ms == 900.0
    assert metrics.speaker_identification_ms == 850.0
    assert metrics.asr_endpoint_to_stage_complete_ms == 1_000.0

    record = metrics.as_record()
    assert record["asr_endpoint_to_final_callback_ms"] == 400.0
    assert record["speaker_endpoint_to_completed_ms"] == 900.0
    assert record["speaker_identification_ms"] == 850.0
    assert record["asr_endpoint_to_stage_complete_ms"] == 1_000.0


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


def test_jsonl_sinks_share_a_path_lock_for_concurrent_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "turns.jsonl"
    first_sink = JsonlMetricsSink(path)
    second_sink = JsonlMetricsSink(path.resolve())
    write_barrier = Barrier(2)
    original_open = Path.open

    class InterleavingBinaryStream:
        def __init__(self, stream: object) -> None:
            self.stream = stream

        def __enter__(self) -> "InterleavingBinaryStream":
            self.stream.__enter__()
            return self

        def __exit__(self, *args: object) -> None:
            self.stream.__exit__(*args)

        def write(self, data: bytes) -> int:
            midpoint = len(data) // 2
            self.stream.write(data[:midpoint])
            self.stream.flush()
            try:
                write_barrier.wait(timeout=0.1)
            except BrokenBarrierError:
                pass
            self.stream.write(data[midpoint:])
            return len(data)

    def open_with_interleaving(path_value: Path, *args: object, **kwargs: object) -> object:
        return InterleavingBinaryStream(original_open(path_value, *args, **kwargs))

    with monkeypatch.context() as context:
        context.setattr(Path, "open", open_with_interleaving)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(first_sink.write, TurnMetrics(turn_id="turn-first")),
                executor.submit(second_sink.write, TurnMetrics(turn_id="turn-second")),
            ]
            for future in futures:
                future.result()

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert {record["turn_id"] for record in records} == {"turn-first", "turn-second"}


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
