"""Command-line entry point for running the local voice interaction MVP."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncIterator, Awaitable
from dataclasses import replace
from time import monotonic_ns
from typing import Any, Callable

from voice_interaction.asr import DashScopeAsrProvider, FasterWhisperAsr
from voice_interaction.audio import MicrophoneCapture, Playback, list_devices
from voice_interaction.conversation import ConversationContext
from voice_interaction.config import Settings
from voice_interaction.events import AudioFrame, SpeechSegment, TextDelta, Transcript
from voice_interaction.llm import LlmProvider, OpenAICompatibleLLM
from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics
from voice_interaction.orchestration import VoicePipeline
from voice_interaction.speaker import (
    EcapaSpeakerResolver,
    SpeakerAttribution,
    SpeakerDirectory,
    SpeakerResolver,
)
from voice_interaction.tts import (
    DashScopeCosyVoiceTts,
    DashScopeCosyVoiceWsTts,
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
    *,
    on_speech_started: Callable[[], None] | None = None,
) -> SpeechSegment:
    """Listen until ``endpoint_detector`` emits one completed speech segment."""
    frames: AsyncIterator[AudioFrame] = capture.frames()
    try:
        async for frame in frames:
            speech = endpoint_detector.process(frame)
            if on_speech_started is not None and getattr(
                endpoint_detector, "speech_active", False
            ):
                on_speech_started()
                on_speech_started = None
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


async def _identify_speaker_or_unknown(
    resolver: SpeakerResolver,
    speech: SpeechSegment,
) -> SpeakerAttribution:
    """Keep an optional speaker model failure from discarding ASR output."""
    try:
        return await resolver.identify(speech)
    except asyncio.CancelledError:
        raise
    except Exception:
        return SpeakerAttribution("unknown", "Unknown speaker", 0.0, False)


async def listen_for_realtime_segment(
    capture: Any,
    endpoint_detector: Any,
    session_factory: Callable[[str], object | None],
    *,
    on_speech_started: Callable[[], None] | None = None,
    speaker_resolver: SpeakerResolver | None = None,
) -> tuple[SpeechSegment, Transcript | None]:
    """Capture one segment while optionally streaming frames to cloud ASR."""
    frames: AsyncIterator[AudioFrame] = capture.frames()
    session: object | None = None
    speaker_task: asyncio.Task[SpeakerAttribution] | None = None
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
            if on_speech_started is not None and getattr(
                endpoint_detector, "speech_active", False
            ):
                on_speech_started()
                on_speech_started = None
            if speech is None:
                continue

            transcript: Transcript | None = None
            if session is not None:
                try:
                    asr_task = asyncio.create_task(session.finish())
                    speaker_started_ns: int | None = None
                    if speaker_resolver is not None:
                        speaker_started_ns = monotonic_ns()
                        speaker_task = asyncio.create_task(
                            _identify_speaker_or_unknown(speaker_resolver, speech)
                        )
                    if speaker_task is None:
                        transcript = await asr_task
                    else:
                        transcript, attribution = await asyncio.gather(
                            asr_task,
                            speaker_task,
                        )
                        timings_ns = dict(transcript.timings_ns)
                        if speaker_started_ns is not None:
                            timings_ns["speaker_identification_started_ns"] = (
                                speaker_started_ns
                            )
                        timings_ns["speaker_identification_completed_ns"] = monotonic_ns()
                        transcript = replace(
                            transcript,
                            timings_ns=timings_ns,
                            speaker_id=attribution.speaker_id,
                            speaker_confidence=attribution.confidence,
                            speaker_label=attribution.display_name,
                            speaker_is_new=attribution.is_new_speaker,
                        )
                except Exception:
                    await _cancel_realtime_session(session)
                    if speaker_task is not None and not speaker_task.done():
                        speaker_task.cancel()
                    if speaker_task is not None:
                        await asyncio.gather(speaker_task, return_exceptions=True)
                    speaker_task = None
            return speech, transcript
    finally:
        if speaker_task is not None and not speaker_task.done():
            speaker_task.cancel()
        if speaker_task is not None:
            await asyncio.gather(speaker_task, return_exceptions=True)
        if session is not None:
            await _cancel_realtime_session(session)
        close = getattr(frames, "aclose", None)
        if close is not None:
            await close()

    raise RuntimeError("microphone capture ended before a speech segment was detected")


async def process_turn_with_barge_in(
    pipeline: Any,
    speech: SpeechSegment,
    listen_for_interrupt: Callable[
        [Callable[[], None]], Awaitable[tuple[SpeechSegment, Transcript | None]]
    ],
    *,
    transcript: Transcript | None = None,
) -> tuple[TurnMetrics | None, tuple[SpeechSegment, Transcript | None] | None]:
    """Run one reply while listening for a new user segment that interrupts it."""
    process_kwargs: dict[str, object] = {}
    if transcript is not None:
        process_kwargs["transcript"] = transcript
    process_task = asyncio.create_task(pipeline.process_turn(speech, **process_kwargs))

    # Avoid opening a second microphone stream for turns that finish immediately.
    await asyncio.sleep(0)
    if process_task.done():
        return await process_task, None

    speech_started = asyncio.Event()

    def on_speech_started() -> None:
        speech_started.set()

    interrupt_task = asyncio.create_task(listen_for_interrupt(on_speech_started))
    speech_started_task = asyncio.create_task(speech_started.wait())
    try:
        done, _ = await asyncio.wait(
            {process_task, interrupt_task, speech_started_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if process_task in done:
            interrupt_task.cancel()
            speech_started_task.cancel()
            await asyncio.gather(
                interrupt_task,
                speech_started_task,
                return_exceptions=True,
            )
            return await process_task, None

        if speech_started_task in done:
            cancel_turn = getattr(pipeline, "cancel_turn", None)
            if callable(cancel_turn):
                cancel_turn(speech.turn_id)
            process_task.cancel()
            await asyncio.gather(process_task, return_exceptions=True)
            interrupted = await interrupt_task
            return None, interrupted

        interrupted = await interrupt_task
        process_task.cancel()
        await asyncio.gather(process_task, return_exceptions=True)
        cancel_turn = getattr(pipeline, "cancel_turn", None)
        if callable(cancel_turn):
            cancel_turn(speech.turn_id)
        return None, interrupted
    except BaseException:
        for task in (process_task, interrupt_task, speech_started_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(
            process_task,
            interrupt_task,
            speech_started_task,
            return_exceptions=True,
        )
        raise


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
        disable_thinking=settings.llm_disable_thinking,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    if settings.tts_provider == "cosyvoice":
        cosyvoice_api_key = (
            settings.tts_cosyvoice_api_key
            or settings.asr_dashscope_api_key
            or settings.llm_api_key
        )

        def build_http_cosyvoice_fallback() -> DashScopeCosyVoiceTts:
            return DashScopeCosyVoiceTts(
                api_key=cosyvoice_api_key,
                model=settings.tts_cosyvoice_model,
                voice=settings.tts_cosyvoice_voice,
                sample_rate=settings.tts_cosyvoice_sample_rate,
                workspace=settings.tts_cosyvoice_workspace,
                prewarm_enabled=False,
                prewarm_text=settings.tts_cosyvoice_prewarm_text,
            )

        if settings.tts_cosyvoice_ws_enabled:
            tts = DashScopeCosyVoiceWsTts(
                api_key=cosyvoice_api_key,
                model=settings.tts_cosyvoice_model,
                voice=settings.tts_cosyvoice_voice,
                sample_rate=settings.tts_cosyvoice_sample_rate,
                workspace=settings.tts_cosyvoice_workspace,
                prewarm_enabled=settings.tts_cosyvoice_prewarm_enabled,
                prewarm_text=settings.tts_cosyvoice_prewarm_text,
                fallback_factory=build_http_cosyvoice_fallback,
            )
        else:
            tts = DashScopeCosyVoiceTts(
                api_key=cosyvoice_api_key,
                model=settings.tts_cosyvoice_model,
                voice=settings.tts_cosyvoice_voice,
                sample_rate=settings.tts_cosyvoice_sample_rate,
                workspace=settings.tts_cosyvoice_workspace,
                prewarm_enabled=settings.tts_cosyvoice_prewarm_enabled,
                prewarm_text=settings.tts_cosyvoice_prewarm_text,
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
    speaker_directory: SpeakerDirectory | None = None
    speaker_resolver: SpeakerResolver | None = None
    if settings.speaker_enabled:
        speaker_directory = SpeakerDirectory(
            max_speakers=settings.speaker_max_speakers,
            match_threshold=settings.speaker_match_threshold,
            new_speaker_confirmations=settings.speaker_new_speaker_confirmations,
        )
        speaker_resolver = EcapaSpeakerResolver(
            directory=speaker_directory,
            model_source=settings.speaker_model_source,
            model_dir=settings.speaker_model_dir,
            hf_home=settings.hf_home,
            device=settings.speaker_device,
            min_speech_ms=settings.speaker_min_speech_ms,
        )
    context = ConversationContext(
        max_turns=settings.llm_history_turns,
        max_chars=settings.llm_history_max_chars,
    )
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
            "tts_transport": (
                "websocket"
                if settings.tts_provider == "cosyvoice"
                and settings.tts_cosyvoice_ws_enabled
                else "http_sse"
                if settings.tts_provider == "cosyvoice"
                else settings.tts_provider
            ),
            "tts_model": settings.tts_cosyvoice_model
            if settings.tts_provider == "cosyvoice"
            else None,
            "tts_voice": settings.tts_cosyvoice_voice
            if settings.tts_provider == "cosyvoice"
            else None,
            "conversation_id": context.conversation_id,
        },
        context=context,
        speaker_resolver=speaker_resolver,
        speaker_directory=speaker_directory,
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
        vad=WebRtcVad(
            settings.vad_aggressiveness,
            min_rms_db=settings.vad_min_rms_db,
        ),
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
        metrics.asr_endpoint_to_final_callback_ms,
        metrics.speaker_endpoint_to_completed_ms,
        metrics.asr_endpoint_to_stage_complete_ms,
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
        asr_callback,
        speaker,
        asr_stage_complete,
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
        f"endpoint→ASR final callback {_format_latency(asr_callback)} ms | "
        f"endpoint→speaker 完成 {_format_latency(speaker)} ms | "
        f"endpoint→ASR 阶段完成 {_format_latency(asr_stage_complete)} ms | "
        f"ASR 阶段完成→LLM 首 token {_format_latency(asr_to_llm)} ms | "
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
        warmup = getattr(pipeline, "warmup", None)
        if callable(warmup):
            await warmup()
        endpoint_detector = build_endpoint_detector(settings)
        completed = 0
        pending_turn: tuple[SpeechSegment, Transcript | None] | None = None
        while pending_turn is not None or turns is None or completed < turns:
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
            if pending_turn is not None:
                speech, realtime_transcript = pending_turn
                pending_turn = None
            elif realtime_factory is None:
                speech = await listen_for_segment(capture, endpoint_detector)
                realtime_transcript = None
            else:
                speech, realtime_transcript = await listen_for_realtime_segment(
                    capture,
                    endpoint_detector,
                    realtime_factory,
                    speaker_resolver=getattr(pipeline, "speaker_resolver", None),
                )
            print("识别和回复中...")
            try:
                async def listen_for_interrupt(
                    on_speech_started: Callable[[], None],
                ) -> tuple[
                    SpeechSegment, Transcript | None
                ]:
                    interrupt_endpoint = build_endpoint_detector(settings)
                    if realtime_factory is None:
                        interrupted_speech = await listen_for_segment(
                            capture,
                            interrupt_endpoint,
                            on_speech_started=on_speech_started,
                        )
                        return interrupted_speech, None
                    return await listen_for_realtime_segment(
                        capture,
                        interrupt_endpoint,
                        realtime_factory,
                        on_speech_started=on_speech_started,
                        speaker_resolver=getattr(pipeline, "speaker_resolver", None),
                    )

                metrics, interrupted = await process_turn_with_barge_in(
                    pipeline,
                    speech,
                    listen_for_interrupt,
                    transcript=realtime_transcript,
                )
                if interrupted is not None:
                    print()
                    pending_turn = interrupted
                    continue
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
