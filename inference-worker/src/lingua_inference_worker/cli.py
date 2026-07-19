from __future__ import annotations

import logging
import sys
from typing import TextIO

from .protocol import serve


def _configure_standard_streams() -> tuple[TextIO, TextIO]:
    # Why not inherit the Windows code page: JSONL is an inter-process protocol and must be UTF-8 everywhere.
    sys.stdin.reconfigure(encoding="utf-8", errors="strict", newline=None)
    sys.stdout.reconfigure(encoding="utf-8", errors="strict", newline="\n")
    # Why not use strict errors for diagnostics: an unencodable log must not terminate the worker.
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
    return sys.stdin, sys.stdout


def main() -> int:
    stdin, stdout = _configure_standard_streams()
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        serve(stdin, stdout)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
