from voice_interaction.cli import main


def test_scaffold_cli_prints_readiness_message(capsys) -> None:
    assert main([]) == 0
    assert capsys.readouterr().out == (
        "Voice Interaction MVP scaffold is ready. "
        "Runtime commands will be added in subsequent implementation tasks.\n"
    )


def test_scaffold_cli_prints_project_version(capsys) -> None:
    assert main(["--version"]) == 0
    assert "0.1.0" in capsys.readouterr().out
