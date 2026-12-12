"""Convenience entrypoint so `.venv\\Scripts\\python run.py` works without PYTHONPATH."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from coinrush.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
