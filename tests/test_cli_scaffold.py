from voice_interaction.cli import build_parser, main


def test_cli_uses_no_turn_limit_for_continuous_dialogue() -> None:
    assert build_parser().parse_args([]).turns is None


def test_scaffold_cli_prints_project_version(capsys) -> None:
    assert main(["--version"]) == 0
    assert "0.1.0" in capsys.readouterr().out
