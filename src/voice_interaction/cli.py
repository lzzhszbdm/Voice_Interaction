"""Command-line entry point for running the local voice interaction MVP."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Callable

from voice_interaction.asr import DashScopeAsrProvider, FasterWhisperAsr
from voice_interaction.audio import MicrophoneCapture, Playback, list_devices
from voice_interaction.config import Settings
from voice_interaction.events import AudioFrame, SpeechSegment, TextDelta, Transcript
from voice_interaction.llm import LlmProvider, OpenAICompatibleLLM
from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics
from voice_interaction.orchestration import VoicePipeline
from voice_interaction.tts import (
    DashScopeCosyVoiceTts,
    EdgeTts,
    PiperTts,
    SherpaOnnxTts,
)
from voice_interaction.vad.webrtc_endpoint import EndpointDetector, WebRtcVad


_VERSION = "0.1.0"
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
        help="Capture and process at most N turns; omit for continuous dialogue.",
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


async def _cancel_realtime_session(session: object) -> None:
    cancel = getattr(session, "cancel", None)
    if not callable(cancel):
        return
    try:
        await cancel()
    except Exception:
        pass


async def listen_for_realtime_segment(
    capture: Any,
    endpoint_detector: Any,
    session_factory: Callable[[str], object | None],
) -> tuple[SpeechSegment, Transcript | None]:
    """Capture one segment while optionally streaming frames to cloud ASR."""
    frames: AsyncIterator[AudioFrame] = capture.frames()
    session: object | None = None
    try:
        try:
            session = session_factory(endpoint_detector.current_turn_id)
            if session is not None:
                await session.start()
        except Exception:
            if session is not None:
                await _cancel_realtime_session(session)
            session = None

        async for frame in frames:
            if session is not None:
                try:
                    await session.send_frame(frame)
                except Exception:
                    await _cancel_realtime_session(session)
                    session = None

            speech = endpoint_detector.process(frame)
            if speech is None:
                continue

            transcript: Transcript | None = None
            if session is not None:
                try:
                    transcript = await session.finish()
                except Exception:
                    await _cancel_realtime_session(session)
            return speech, transcript
    finally:
        if session is not None:
            await _cancel_realtime_session(session)
        close = getattr(frames, "aclose", None)
        if close is not None:
            await close()

    raise RuntimeError("microphone capture ended before a speech segment was detected")


def build_pipeline(
    settings: Settings,
    *,
    on_transcript: Callable[[Transcript], None] | None = None,
    on_reply_delta: Callable[[TextDelta], None] | None = None,
) -> tuple[MicrophoneCapture, VoicePipeline, LlmProvider]:
    """Create the real local adapters used for every requested interaction turn."""
    if settings.asr_provider == "dashscope":
        asr = DashScopeAsrProvider(
            api_key=settings.asr_dashscope_api_key or settings.llm_api_key,
            model=settings.asr_dashscope_model,
            language_hints=[settings.asr_language] if settings.asr_language else None,
            workspace=settings.asr_workspace,
            realtime_enabled=settings.asr_realtime_enabled,
        )
    elif settings.asr_provider == "faster_whisper":
        asr = FasterWhisperAsr(
            model_name=settings.asr_model,
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
            language=settings.asr_language,
            download_root=settings.asr_download_root,
            hf_home=settings.hf_home,
        )
    else:
        raise ValueError(
            "Unsupported ASR provider: "
            f"{settings.asr_provider!r}. Use 'dashscope' or 'faster_whisper'."
        )
    llm = OpenAICompatibleLLM(
        model=settings.llm_model,
        system_prompt=settings.llm_system_prompt,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    if settings.tts_provider == "cosyvoice":
        tts = DashScopeCosyVoiceTts(
            api_key=(
                settings.tts_cosyvoice_api_key
                or settings.asr_dashscope_api_key
                or settings.llm_api_key
            ),
            model=settings.tts_cosyvoice_model,
            voice=settings.tts_cosyvoice_voice,
            sample_rate=settings.tts_cosyvoice_sample_rate,
            workspace=settings.tts_cosyvoice_workspace,
        )
    elif settings.tts_provider == "sherpa_onnx":
        tts = SherpaOnnxTts(
            model_path=settings.tts_sherpa_model,
            tokens_path=settings.tts_sherpa_tokens,
            lexicon_path=settings.tts_sherpa_lexicon,
            data_dir=settings.tts_sherpa_data_dir,
            num_threads=settings.tts_sherpa_num_threads,
            speed=settings.tts_sherpa_speed,
            speaker_id=settings.tts_sherpa_speaker_id,
        )
    elif settings.tts_provider == "edge_tts":
        tts = EdgeTts(
            voice=settings.tts_edge_voice,
            speed=settings.tts_edge_speed,
        )
    elif settings.tts_provider == "piper":
        tts = PiperTts(
            model_path=settings.piper_model,
            config_path=settings.piper_config,
            executable=settings.piper_executable,
        )
    else:
        raise ValueError(
            "Unsupported TTS provider: "
            f"{settings.tts_provider!r}. Use 'cosyvoice', 'sherpa_onnx', "
            "'edge_tts', or 'piper'."
        )
    playback = Playback(output_device=settings.output_device)
    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(settings.metrics_path),
        max_reply_chunk_chars=settings.max_reply_chunk_chars,
        first_tts_max_wait_ms=settings.first_tts_max_wait_ms,
        metadata={
            "experiment": settings.experiment,
            "asr_provider": settings.asr_provider,
            "asr_model": settings.asr_dashscope_model
            if settings.asr_provider == "dashscope"
            else settings.asr_model,
            "asr_mode": "realtime"
            if settings.asr_realtime_enabled and settings.asr_provider == "dashscope"
            else "batch",
            "llm_model": settings.llm_model,
            "tts_provider": settings.tts_provider,
            "tts_model": settings.tts_cosyvoice_model
            if settings.tts_provider == "cosyvoice"
            else None,
            "tts_voice": settings.tts_cosyvoice_voice
            if settings.tts_provider == "cosyvoice"
            else None,
        },
        on_transcript=on_transcript,
        on_reply_delta=on_reply_delta,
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


def _turn_latencies(metrics: TurnMetrics) -> tuple[float | None, ...]:
    tts_first_audio = (
        "tts_first_audio_ns"
        if "tts_first_audio_ns" in metrics.timestamps_ns
        else "tts_first_chunk_ns"
    )
    playback_queue_first_write = (
        "playback_queue_first_write_ns"
        if "playback_queue_first_write_ns" in metrics.timestamps_ns
        else "playback_started_ns"
    )
    tts_request_to_audio = metrics.tts_request_to_first_audio_ms
    if tts_request_to_audio is None:
        tts_request_to_audio = metrics.elapsed_ms("llm_first_token_ns", tts_first_audio)
    return (
        metrics.elapsed_ms("last_voice_ns", "endpoint_detected_ns"),
        metrics.elapsed_ms("endpoint_detected_ns", "asr_final_ns"),
        metrics.elapsed_ms("asr_final_ns", "llm_first_token_ns"),
        metrics.elapsed_ms("llm_first_token_ns", "tts_request_started_ns"),
        tts_request_to_audio,
        metrics.elapsed_ms(tts_first_audio, playback_queue_first_write),
        metrics.elapsed_ms("playback_queue_first_write_ns", "playback_device_started_ns"),
        metrics.eou_to_first_audio_ms,
    )


def _format_latency(milliseconds: float | None) -> str:
    return "n/a" if milliseconds is None else f"{milliseconds:.3f}"


def _turn_summary(metrics: TurnMetrics) -> str:
    (
        vad,
        asr,
        asr_to_llm,
        llm_to_tts_request,
        tts_request_to_audio,
        audio_to_queue,
        queue_to_device,
        first_audio,
    ) = _turn_latencies(metrics)
    return (
        "耗时（毫秒）："
        f"VAD 收尾 {_format_latency(vad)} ms | "
        f"endpoint→ASR final {_format_latency(asr)} ms | "
        f"ASR final→LLM 首 token {_format_latency(asr_to_llm)} ms | "
        f"LLM 首 token→TTS 请求 {_format_latency(llm_to_tts_request)} ms | "
        f"TTS 请求→首音频 {_format_latency(tts_request_to_audio)} ms | "
        f"首音频→播放队列 {_format_latency(audio_to_queue)} ms | "
        f"队列→设备首帧 {_format_latency(queue_to_device)} ms | "
        f"说完→首声 {_format_latency(first_audio)} ms"
    )


async def run_turns(settings: Settings, turns: int | None) -> None:
    """Capture and process turns until the optional limit is reached."""
    reply_started = False

    def on_transcript(transcript: Transcript) -> None:
        print(f"用户: {transcript.text}")

    def on_reply_delta(delta: TextDelta) -> None:
        nonlocal reply_started
        if not reply_started:
            print("助手: ", end="", flush=True)
            reply_started = True
        print(delta.text, end="", flush=True)

    capture, pipeline, llm = build_pipeline(
        settings,
        on_transcript=on_transcript,
        on_reply_delta=on_reply_delta,
    )
    try:
        endpoint_detector = build_endpoint_detector(settings)
        completed = 0
        while turns is None or completed < turns:
            completed += 1
            reply_started = False
            print("请说话...")
            realtime_factory = None
            if getattr(settings, "asr_realtime_enabled", False):
                candidate_factory = getattr(
                    pipeline,
                    "create_realtime_asr_session",
                    None,
                )
                if callable(candidate_factory):
                    realtime_factory = candidate_factory
            if realtime_factory is None:
                speech = await listen_for_segment(capture, endpoint_detector)
                realtime_transcript = None
            else:
                speech, realtime_transcript = await listen_for_realtime_segment(
                    capture,
                    endpoint_detector,
                    realtime_factory,
                )
            print("识别和回复中...")
            try:
                if realtime_transcript is None:
                    metrics = await pipeline.process_turn(speech)
                else:
                    metrics = await pipeline.process_turn(
                        speech,
                        transcript=realtime_transcript,
                    )
            except Exception as error:
                if str(error) == "ASR returned empty transcript":
                    print("本轮没有识别到清晰语音，请再说一次。")
                else:
                    print("本轮处理失败，已记录到日志，请再说一次。")
                continue
            print()
            print(_turn_summary(metrics))
    finally:
        try:
            close_pipeline = getattr(pipeline, "aclose", None)
            if callable(close_pipeline):
                await close_pipeline()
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
    if args.turns is not None and args.turns < 1:
        parser.error("--turns must be at least 1")

    try:
        asyncio.run(run_turns(Settings(), args.turns))
    except KeyboardInterrupt:
        print("\n已停止对话。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
