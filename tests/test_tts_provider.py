from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


async def test_synthesize_invokes_piper_and_returns_timed_mono_audio(
    tmp_path: Path,
) -> None:
    from voice_interaction.tts.piper_provider import PiperTts

    model_path = tmp_path / "zh.onnx"
    config_path = tmp_path / "zh.onnx.json"
    model_path.write_bytes(b"model")
    config_path.write_text("{}", encoding="utf-8")
    calls: list[tuple[list[str], str]] = []

    def fake_runner(command: list[str], text: str) -> None:
        calls.append((command, text))
        output_path = Path(command[command.index("--output_file") + 1])
        sf.write(
            output_path,
            np.array([[0.25, 0.75], [-0.5, 0.5]], dtype=np.float32),
            22_050,
        )

    provider = PiperTts(
        model_path=model_path,
        config_path=config_path,
        executable="piper-test",
        runner=fake_runner,
        clock=lambda: 123_456,
    )

    audio = await provider.synthesize("turn-tts", "你好，机器人。")

    assert len(calls) == 1
    command, text = calls[0]
    assert command[:6] == [
        "piper-test",
        "--model",
        str(model_path),
        "--config",
        str(config_path),
        "--output_file",
    ]
    assert command[6].endswith("output.wav")
    assert text == "你好，机器人。"
    assert audio.turn_id == "turn-tts"
    assert audio.sample_rate == 22_050
    assert audio.generated_ns == 123_456
    assert audio.samples.dtype == np.float32
    assert audio.samples.ndim == 1
    np.testing.assert_allclose(audio.samples, np.array([0.5, 0.0], dtype=np.float32))


async def test_synthesize_reports_a_missing_model_before_running_piper(
    tmp_path: Path,
) -> None:
    from voice_interaction.tts.piper_provider import PiperTts

    config_path = tmp_path / "zh.onnx.json"
    config_path.write_text("{}", encoding="utf-8")
    called = False

    def fake_runner(command: list[str], text: str) -> None:
        nonlocal called
        called = True

    provider = PiperTts(
        model_path=tmp_path / "missing.onnx",
        config_path=config_path,
        runner=fake_runner,
    )

    with pytest.raises(FileNotFoundError, match="Piper model file does not exist"):
        await provider.synthesize("turn-missing", "你好")

    assert not called


async def test_synthesize_reports_piper_cli_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from voice_interaction.tts import piper_provider

    model_path = tmp_path / "zh.onnx"
    config_path = tmp_path / "zh.onnx.json"
    model_path.write_bytes(b"model")
    config_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        piper_provider.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=2, stderr="bad model"),
    )
    provider = piper_provider.PiperTts(model_path, config_path)

    with pytest.raises(
        RuntimeError,
        match="Piper synthesis failed with exit code 2: bad model",
    ):
        await provider.synthesize("turn-cli-error", "你好")


def test_run_piper_encodes_text_input_as_utf_8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts import piper_provider

    captured: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        captured["command"] = args[0]
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(piper_provider.subprocess, "run", fake_run)

    piper_provider._run_piper(["piper", "--model", "zh.onnx"], "你好，机器人。")

    assert captured["command"] == ["piper", "--model", "zh.onnx"]
    assert captured["input"] == "你好，机器人。"
    assert captured["text"] is True
    assert captured["encoding"] == "utf-8"
