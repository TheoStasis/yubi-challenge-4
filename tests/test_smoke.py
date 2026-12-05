"""Bootstrap and CLI smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

from voice_guard.cli import main


def test_python_version_is_3_12() -> None:
    """Ensure deterministic Python 3.12 runtime."""
    assert sys.version_info[:2] == (3, 12)


def test_cli_smoke(capsys, tmp_path: Path) -> None:
    """Ensure CLI runs cleanly offline with small call count."""
    out_path = tmp_path / "smoke_report.json"
    rc = main(["--calls", "20", "--json-out", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "status=READY" in captured.out
    assert out_path.exists()
