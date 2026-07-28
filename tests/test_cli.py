import asyncio
import json

import numpy as np
import pytest

from voice_interaction.events import AudioFrame, SpeechSegment
from voice_interaction.vad.webrtc_endpoint import EndpointDetector


def test_list_devices_does_not_construct_settings(monkeypatch, capsys) -> None:
    import voice_interaction.cli as cli

    def settings_must_not_be_constructed() -> object:
        raise AssertionError("--list-devices must not load Settings")

    monkeypatch.setattr(cli, "Settings", settings_must_not_be_constructed)
    monkeypatch.setattr(
        cli,
        "list_devices",
        lambda: [{"index": 4, "name": "Test microphone", "inputs": 1}],
    )

    assert cli.main(["--list-devices"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"index": 4, "name": "Test microphone", "inputs": 1}
    ]


def test_listen_for_segment_processes_fake_capture_with_fake_vad() -> None:
    import voice_interaction.cli as cli

    speech_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=0,
    )
    silence_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=120,
        sequence=1,
    )

    class FakeCapture:
        def __init__(self) -> None:
            self.closed = False

        async def frames(self):
            try:
                yield speech_frame
                yield silence_frame
                raise AssertionError("listener did not stop after the endpoint")
            finally:
                self.closed = True

    class FakeVad:
        def __init__(self) -> None:
            self.frames: list[AudioFrame] = []

        def is_speech(self, received: AudioFrame) -> bool:
            self.frames.append(received)
            return received is speech_frame

    capture = FakeCapture()
    vad = FakeVad()
    endpoint = EndpointDetector(
        vad=vad,
        start_frames=1,
        end_silence_frames=1,
        pre_roll_frames=0,
    )

    speech = asyncio.run(cli.listen_for_segment(capture, endpoint))
    assert speech.samples.size == 640
    assert speech.speech_started_ns == 100
    assert speech.last_voice_ns == 100
    assert speech.endpoint_detected_ns == 120
    assert vad.frames == [speech_frame, silence_frame]
    assert capture.closed is True


def test_run_turns_closes_llm_when_endpoint_setup_fails(monkeypatch) -> None:
    import voice_interaction.cli as cli

    class FakeLlm:
        def __init__(self) -> None:
            self.close_calls = 0

        async def aclose(self) -> None:
            self.close_calls += 1

    llm = FakeLlm()

    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda settings: (object(), object(), llm),
    )

    def endpoint_setup_fails(settings: object) -> object:
        raise RuntimeError("endpoint initialization failed")

    monkeypatch.setattr(cli, "build_endpoint_detector", endpoint_setup_fails)

    with pytest.raises(RuntimeError, match="endpoint initialization failed"):
        asyncio.run(cli.run_turns(object(), 1))

    assert llm.close_calls == 1
