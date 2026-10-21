"""Command-line entry point for the software-team-performance pipeline."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stp",
        description="Software team performance analysis pipeline.",
    )
    parser.parse_args(argv)
    # TODO: wire extraction -> calculation -> plotting stages here.
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
