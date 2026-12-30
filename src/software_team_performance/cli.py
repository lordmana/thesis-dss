from __future__ import annotations

import argparse
from typing import Sequence

from software_team_performance.evaluation.pipeline import main as step6_main
from software_team_performance.explanation.pipeline import main as step7_main
from software_team_performance.extraction.pipeline import main as step1_main
from software_team_performance.features_targets.pipeline import main as step3_main
from software_team_performance.preparation.pipeline import main as step2_main
from software_team_performance.splitting.pipeline import main as step4_main
from software_team_performance.training.pipeline import main as step5_main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stp")
    subparsers = parser.add_subparsers(dest="command")
    step1_parser = subparsers.add_parser("step1")
    step1_parser.add_argument("--project-root", type=str, default=None)
    step1_parser.add_argument("--refresh-stats-cache", action="store_true")
    step1_parser.add_argument("--rebuild-parquet", action="store_true")

    step2_parser = subparsers.add_parser("step2")
    step2_parser.add_argument("--project-root", type=str, default=None)
    step2_parser.add_argument("--dry-run", action="store_true")

    step3_parser = subparsers.add_parser("step3")
    step3_parser.add_argument("--project-root", type=str, default=None)
    step3_parser.add_argument("--max-workers", type=int, default=None)
    step3_parser.add_argument("--dry-run", action="store_true")

    step4_parser = subparsers.add_parser("step4")
    step4_parser.add_argument("--project-root", type=str, default=None)
    step4_parser.add_argument("--dry-run", action="store_true")

    step5_parser = subparsers.add_parser("step5")
    step5_parser.add_argument("--project-root", type=str, default=None)
    step5_parser.add_argument("--optuna-trials", type=int, default=None)
    step5_parser.add_argument("--n-jobs", type=int, default=None)
    step5_parser.add_argument("--dry-run", action="store_true")

    step6_parser = subparsers.add_parser("step6")
    step6_parser.add_argument("--project-root", type=str, default=None)
    step6_parser.add_argument("--bootstrap-reps", type=int, default=None)
    step6_parser.add_argument("--n-jobs", type=int, default=None)
    step6_parser.add_argument("--dry-run", action="store_true")

    step7_parser = subparsers.add_parser("step7")
    step7_parser.add_argument("--project-root", type=str, default=None)
    step7_parser.add_argument("--target-kind", choices=["tps", "native_pr"], default=None)
    step7_parser.add_argument("--background-size", type=int, default=None)
    step7_parser.add_argument("--bootstrap-reps", type=int, default=None)
    step7_parser.add_argument("--n-jobs", type=int, default=None)
    step7_parser.add_argument("--dry-run", action="store_true")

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

    if args.command == "step2":
        forwarded_step2: list[str] = list(remaining)
        if args.project_root:
            forwarded_step2.extend(["--project-root", args.project_root])
        if args.dry_run:
            forwarded_step2.append("--dry-run")
        return step2_main(forwarded_step2)

    if args.command == "step3":
        forwarded_step3: list[str] = list(remaining)
        if args.project_root:
            forwarded_step3.extend(["--project-root", args.project_root])
        if args.max_workers is not None:
            forwarded_step3.extend(["--max-workers", str(args.max_workers)])
        if args.dry_run:
            forwarded_step3.append("--dry-run")
        return step3_main(forwarded_step3)

    if args.command == "step4":
        forwarded_step4: list[str] = list(remaining)
        if args.project_root:
            forwarded_step4.extend(["--project-root", args.project_root])
        if args.dry_run:
            forwarded_step4.append("--dry-run")
        return step4_main(forwarded_step4)

    if args.command == "step5":
        forwarded_step5: list[str] = list(remaining)
        if args.project_root:
            forwarded_step5.extend(["--project-root", args.project_root])
        if args.optuna_trials is not None:
            forwarded_step5.extend(["--optuna-trials", str(args.optuna_trials)])
        if args.n_jobs is not None:
            forwarded_step5.extend(["--n-jobs", str(args.n_jobs)])
        if args.dry_run:
            forwarded_step5.append("--dry-run")
        return step5_main(forwarded_step5)

    if args.command == "step6":
        forwarded_step6: list[str] = list(remaining)
        if args.project_root:
            forwarded_step6.extend(["--project-root", args.project_root])
        if args.bootstrap_reps is not None:
            forwarded_step6.extend(["--bootstrap-reps", str(args.bootstrap_reps)])
        if args.n_jobs is not None:
            forwarded_step6.extend(["--n-jobs", str(args.n_jobs)])
        if args.dry_run:
            forwarded_step6.append("--dry-run")
        return step6_main(forwarded_step6)

    if args.command == "step7":
        forwarded_step7: list[str] = list(remaining)
        if args.project_root:
            forwarded_step7.extend(["--project-root", args.project_root])
        if args.target_kind is not None:
            forwarded_step7.extend(["--target-kind", args.target_kind])
        if args.background_size is not None:
            forwarded_step7.extend(["--background-size", str(args.background_size)])
        if args.bootstrap_reps is not None:
            forwarded_step7.extend(["--bootstrap-reps", str(args.bootstrap_reps)])
        if args.n_jobs is not None:
            forwarded_step7.extend(["--n-jobs", str(args.n_jobs)])
        if args.dry_run:
            forwarded_step7.append("--dry-run")
        return step7_main(forwarded_step7)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
