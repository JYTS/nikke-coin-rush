from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_main_module_does_not_import_mss_or_cv2_before_main() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    code = (
        "import sys, coinrush.__main__; "
        "assert 'mss' not in sys.modules, 'mss imported too early'; "
        "assert 'cv2' not in sys.modules, 'cv2 imported too early'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
