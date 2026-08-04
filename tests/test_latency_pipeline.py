from __future__ import annotations

import json
from pathlib import Path

from voice_interaction.metrics import TurnMetrics


def test_turn_metrics_preserves_compatibility_aliases_and_metadata() -> None:
    metrics = TurnMetrics(
        turn_id="turn-1",
        metadata={"experiment": "p0", "llm_model": "qwen-flash"},
    )
    metrics.mark("tts_request_started_ns", 1_000_000_000)
    metrics.mark("tts_first_audio_ns", 1_250_000_000)
    metrics.mark("tts_first_chunk_ns", 1_250_000_000)

    record = metrics.as_record()

    assert record["metadata"] == {"experiment": "p0", "llm_model": "qwen-flash"}
    assert record["tts_request_to_first_audio_ms"] == 250.0
    assert record["timestamps_ns"]["tts_first_chunk_ns"] == 1_250_000_000


def test_latency_summary_groups_records_and_reports_percentiles() -> None:
    from importlib.util import module_from_spec, spec_from_file_location

    script_path = Path(__file__).parents[1] / "scripts" / "summarize_latency.py"
    spec = spec_from_file_location("summarize_latency_for_test", script_path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    records = [
        {
            "metadata": {"experiment": "a"},
            "error": None,
            "timestamps_ns": {
                "last_voice_ns": 0,
                "endpoint_detected_ns": 100_000_000,
                "asr_final_ns": 400_000_000,
            },
        },
        {
            "metadata": {"experiment": "a"},
            "error": None,
            "timestamps_ns": {
                "last_voice_ns": 0,
                "endpoint_detected_ns": 200_000_000,
                "asr_final_ns": 600_000_000,
            },
        },
        {
            "metadata": {"experiment": "b"},
            "error": "RuntimeError: timeout",
            "timestamps_ns": {},
        },
    ]

    summaries = module.summarize_records(records, ("experiment",))

    assert summaries[("a",)]["turns"] == 2
    assert summaries[("a",)]["failure_rate"] == 0.0
    assert (
        summaries[("a",)]["stages"]["asr_endpoint_to_final_ms"]["p50_ms"]
        == 350.0
    )
    assert summaries[("b",)]["failure_rate"] == 1.0
    assert (
        summaries[("b",)]["stages"]["asr_endpoint_to_final_ms"]["p50_ms"] is None
    )


def test_latency_summary_separates_asr_callback_speaker_and_stage_completion() -> None:
    from importlib.util import module_from_spec, spec_from_file_location

    script_path = Path(__file__).parents[1] / "scripts" / "summarize_latency.py"
    spec = spec_from_file_location("summarize_latency_split_for_test", script_path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    records = [
        {
            "metadata": {"experiment": "split"},
            "error": None,
            "timestamps_ns": {
                "endpoint_detected_ns": 1_000_000_000,
                "asr_final_callback_ns": 1_400_000_000,
                "speaker_identification_started_ns": 1_050_000_000,
                "speaker_identification_completed_ns": 1_900_000_000,
                "asr_stage_complete_ns": 2_000_000_000,
            },
        }
    ]

    stages = module.summarize_records(records, ("experiment",))[("split",)]["stages"]

    assert stages["asr_endpoint_to_final_callback_ms"]["p50_ms"] == 400.0
    assert stages["speaker_endpoint_to_completed_ms"]["p50_ms"] == 900.0
    assert stages["asr_endpoint_to_stage_complete_ms"]["p50_ms"] == 1_000.0


def test_latency_summary_rejects_empty_input(tmp_path: Path, capsys) -> None:
    from importlib.util import module_from_spec, spec_from_file_location

    script_path = Path(__file__).parents[1] / "scripts" / "summarize_latency.py"
    spec = spec_from_file_location("summarize_latency_empty_test", script_path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")

    assert module.main(["--path", str(path)]) == 2
    assert "No records found" in capsys.readouterr().err


def test_pipeline_metrics_record_failure_stage_and_stop_timestamp() -> None:
    # The production pipeline contract is covered by test_pipeline.py; this
    # assertion keeps the serialized failure fields explicit at the model edge.
    metrics = TurnMetrics(
        turn_id="turn-failed",
        error="RuntimeError: timeout",
        failure_stage="tts",
    )
    metrics.mark("playback_stopped_ns", 42)

    record = json.loads(json.dumps(metrics.as_record()))

    assert record["failure_stage"] == "tts"
    assert record["timestamps_ns"]["playback_stopped_ns"] == 42
