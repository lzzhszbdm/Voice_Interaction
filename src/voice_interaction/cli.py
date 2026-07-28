"""Command-line entry point for running the local voice interaction MVP."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from voice_interaction.asr import FasterWhisperAsr
from voice_interaction.audio import MicrophoneCapture, Playback, list_devices
from voice_interaction.config import Settings
from voice_interaction.events import AudioFrame, SpeechSegment
from voice_interaction.llm import LlmProvider, OpenAICompatibleLLM
from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics
from voice_interaction.orchestration import VoicePipeline
from voice_interaction.tts import PiperTts
from voice_interaction.vad.webrtc_endpoint import EndpointDetector, WebRtcVad


_VERSION = "0.1.0"
_READY_MESSAGE = (
    "Voice Interaction MVP scaffold is ready. "
    "Runtime commands will be added in subsequent implementation tasks."
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser without loading runtime configuration."""
    parser = argparse.ArgumentParser(
        description="Run the Voice Interaction MVP from a local microphone."
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the project version and exit.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print detected audio devices as JSON and exit.",
    )
    parser.add_argument(
        "--turns",
        type=int,
        metavar="N",
        help="Capture and process exactly N completed speech turns.",
    )
    return parser


async def listen_for_segment(
    capture: Any,
    endpoint_detector: Any,
) -> SpeechSegment:
    """Listen until ``endpoint_detector`` emits one completed speech segment."""
    frames: AsyncIterator[AudioFrame] = capture.frames()
    try:
        async for frame in frames:
            speech = endpoint_detector.process(frame)
            if speech is not None:
                return speech
    finally:
        close = getattr(frames, "aclose", None)
        if close is not None:
            await close()

    raise RuntimeError("microphone capture ended before a speech segment was detected")


def build_pipeline(
    settings: Settings,
) -> tuple[MicrophoneCapture, VoicePipeline, LlmProvider]:
    """Create the real local adapters used for every requested interaction turn."""
    asr = FasterWhisperAsr(
        model_name=settings.asr_model,
        device=settings.asr_device,
        compute_type=settings.asr_compute_type,
        language=settings.asr_language,
        download_root=settings.asr_download_root,
        hf_home=settings.hf_home,
    )
    llm = OpenAICompatibleLLM(
        model=settings.llm_model,
        system_prompt=settings.llm_system_prompt,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    tts = PiperTts(
        model_path=settings.piper_model,
        config_path=settings.piper_config,
        executable=settings.piper_executable,
    )
    playback = Playback(output_device=settings.output_device)
    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(settings.metrics_path),
    )
    capture = MicrophoneCapture(
        sample_rate=settings.sample_rate,
        frame_samples=settings.frame_samples,
        input_device=settings.input_device,
    )
    return capture, pipeline, llm


def build_endpoint_detector(settings: Settings) -> EndpointDetector:
    """Create the configured WebRTC VAD endpoint detector."""
    return EndpointDetector(
        vad=WebRtcVad(settings.vad_aggressiveness),
        start_frames=settings.vad_start_frames,
        end_silence_frames=settings.vad_end_silence_ms // settings.frame_ms,
        pre_roll_frames=settings.vad_pre_roll_ms // settings.frame_ms,
    )


def _turn_summary(metrics: TurnMetrics) -> dict[str, object]:
    return {
        "turn_id": metrics.turn_id,
        "asr": metrics.transcript,
        "llm": metrics.reply_text,
        "eou_to_first_audio_ms": metrics.eou_to_first_audio_ms,
    }


async def run_turns(settings: Settings, turns: int) -> None:
    """Capture and process the requested number of completed voice turns."""
    capture, pipeline, llm = build_pipeline(settings)
    try:
        endpoint_detector = build_endpoint_detector(settings)
        for _ in range(turns):
            speech = await listen_for_segment(capture, endpoint_detector)
            metrics = await pipeline.process_turn(speech)
            print(json.dumps(_turn_summary(metrics), ensure_ascii=False))
    finally:
        await llm.aclose()


def main(argv: list[str] | None = None) -> int:
    """Run device discovery or the configured voice interaction pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"voice-interaction-mvp {_VERSION}")
        return 0
    if args.list_devices:
        print(json.dumps(list_devices(), ensure_ascii=False))
        return 0
    if args.turns is None:
        print(_READY_MESSAGE)
        return 0
    if args.turns < 1:
        parser.error("--turns must be at least 1")

    asyncio.run(run_turns(Settings(), args.turns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
