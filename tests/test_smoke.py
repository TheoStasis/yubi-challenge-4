"""Phase 0 bootstrap smoke tests."""

from __future__ import annotations

import sys

from voice_guard.cli import main


def test_python_version_is_3_12() -> None:
    """Ensure deterministic Python 3.12 runtime."""
    assert sys.version_info[:2] == (3, 12)


def test_cli_smoke(capsys) -> None:
    """Ensure CLI runs cleanly offline."""
    rc = main()
    captured = capsys.readouterr()
    assert rc == 0
    assert "status=READY" in captured.out
