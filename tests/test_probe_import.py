"""Regression tests for standalone post-training diagnostic entry points."""
from pathlib import Path
import subprocess
import sys


def test_procedural_representation_probe_imports_from_repository_root():
    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / "probe_procedural_representations.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--checkpoint" in result.stdout
    assert "--data_dir" in result.stdout
