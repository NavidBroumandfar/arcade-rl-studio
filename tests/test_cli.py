from __future__ import annotations

from arcade_rl.cli import main


def test_unified_cli_help_is_available(capsys: object) -> None:
    assert main(["--help"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "serve" in output
    assert "preflight" in output
    assert "run" in output
