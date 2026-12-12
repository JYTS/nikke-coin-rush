"""Package entrypoint. Sets DPI awareness BEFORE importing mss/cv2."""

from __future__ import annotations

import sys
from typing import Sequence

from coinrush.dpi import set_dpi_awareness


def main(argv: Sequence[str] | None = None) -> int:
    dpi_status = set_dpi_awareness()
    from coinrush.cli import main as cli_main

    return cli_main(argv=argv, dpi_status=dpi_status)


if __name__ == "__main__":
    sys.exit(main())
