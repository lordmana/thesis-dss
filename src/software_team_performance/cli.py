from __future__ import annotations

import argparse
from typing import Sequence

from software_team_performance.extraction.pipeline import main as step1_main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stp")
    subparsers = parser.add_subparsers(dest="command")
    step1_parser = subparsers.add_parser("step1")
    step1_parser.add_argument("--project-root", type=str, default=None)
    step1_parser.add_argument("--refresh-stats-cache", action="store_true")
    step1_parser.add_argument("--rebuild-parquet", action="store_true")

    args, remaining = parser.parse_known_args(argv)
    if args.command == "step1":
        forwarded: list[str] = list(remaining)
        if args.project_root:
            forwarded.extend(["--project-root", args.project_root])
        if args.refresh_stats_cache:
            forwarded.append("--refresh-stats-cache")
        if args.rebuild_parquet:
            forwarded.append("--rebuild-parquet")
        return step1_main(forwarded)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
