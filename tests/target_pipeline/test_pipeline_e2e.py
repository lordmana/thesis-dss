"""End-to-end integration tests verifying T1-T7, output persistence, and CLI execution."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys

import polars as pl
import pytest

# Ensure repository root is on sys.path for scripts import
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.run_target_pipeline import main as cli_main, parse_audit_csv
from software_team_performance.target_pipeline.config import PipelineConfig
from software_team_performance.target_pipeline.contracts import (
    DIAGNOSTICS_TOP_KEYS,
    GLOBAL_WEEK_TARGETS_SCHEMA,
    REPO_WEEK_TARGETS_SCHEMA,
    assert_exact_schema,
)
from software_team_performance.target_pipeline.io import write_outputs
from software_team_performance.target_pipeline.pipeline import run_pipeline


class TestPipelineE2E:
    """End-to-end tests for the entire target pipeline."""

    def test_run_pipeline_e2e_t1_through_t7(
        self,
        synthetic_raw_events: pl.DataFrame,
        synthetic_week_coverage: pl.DataFrame,
        synthetic_repo_alias: pl.DataFrame,
        small_cfg: PipelineConfig,
        tmp_path: Path,
    ) -> None:
        """Verify T1-T7 across the complete pipeline execution."""
        out_dir = tmp_path / "pipeline_outputs"
        repo_targets, global_targets, diagnostics = run_pipeline(
            df_raw=synthetic_raw_events,
            df_week_coverage=synthetic_week_coverage,
            df_repo_alias=synthetic_repo_alias,
            excluded_repos=["org/excluded"],
            out_dir=out_dir,
            cfg=small_cfg,
            coverage_assumed=False,
        )

        # Schema closure (A1)
        assert_exact_schema(
            repo_targets, REPO_WEEK_TARGETS_SCHEMA, context="e2e.repo_targets"
        )
        assert_exact_schema(
            global_targets, GLOBAL_WEEK_TARGETS_SCHEMA, context="e2e.global_targets"
        )

        # Verify all 12 top-level diagnostics keys exist
        for key in DIAGNOSTICS_TOP_KEYS:
            assert key in diagnostics, f"Missing diagnostic key '{key}'"

        # T2: No cross-repo leakage (org/alpha last week target does not bleed into org/beta)
        alpha_last = repo_targets.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("week_start_date") == date(2022, 5, 16))
        )
        assert alpha_last.height == 1
        assert alpha_last["target_pr_merged_next_wk"][0] is None
        assert alpha_last["target_composite_tps_next_wk"][0] is None

        # T3: Incomplete week (week 10: 2022-03-07) excluded from repo-week;
        # week 9 target is null
        w10_repo = repo_targets.filter(pl.col("week_start_date") == date(2022, 3, 7))
        assert w10_repo.height == 0, "Incomplete week must NOT exist in repo_week_targets"

        w09_alpha = repo_targets.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("week_start_date") == date(2022, 2, 28))
        )
        assert w09_alpha.height == 1
        assert w09_alpha["next_week_start_date"][0] == date(2022, 3, 7)
        assert w09_alpha["target_pr_merged_next_wk"][0] is None
        assert w09_alpha["target_composite_tps_next_wk"][0] is None

        # T4: Merged attribution to merged week W04 (2022-01-24)
        # PR #2 created W02 (2022-01-11), merged W04 (2022-01-25)
        w04_alpha = repo_targets.filter(
            (pl.col("repo_key") == "org/alpha")
            & (pl.col("week_start_date") == date(2022, 1, 24))
        )
        assert w04_alpha.height == 1
        assert w04_alpha["pr_merged"][0] >= 1
        # missing merged_at count tracked
        assert diagnostics["signals"]["merged_missing_merged_at_count"] >= 1

        # T5: Deduplication applied and dedup_mode in meta and signals
        assert diagnostics["meta"]["dedup_mode"] in ("exact", "approximate")
        assert diagnostics["signals"]["dedup_mode"] in ("exact", "approximate")
        assert diagnostics["signals"]["unique_merged_prs"] >= 1

        # T6: Alias merging and tenure start
        repos = set(repo_targets["repo_key"].to_list())
        assert "old/beta" not in repos, "old/beta must be mapped to org/beta"
        assert "org/beta" in repos
        assert "org/gamma" in repos

        # org/gamma starts at W05 (2022-01-31), weeks W01-W04 must not exist
        gamma_rows = repo_targets.filter(pl.col("repo_key") == "org/gamma")
        assert gamma_rows["week_start_date"].min() == date(2022, 1, 31)

        # Excluded repo must not exist
        assert "org/excluded" not in repos

        # Invariant assertions all PASS
        for a_key in ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]:
            assert diagnostics["assertions"][a_key]["status"] == "PASS"

    def test_write_outputs_roundtrip_verification(
        self,
        synthetic_repo_week_targets: pl.DataFrame,
        synthetic_global_week_targets: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Verify verified disk write and read-back assertions."""
        out_dir = tmp_path / "io_test"
        dummy_diag = {k: {"status": "ok"} for k in DIAGNOSTICS_TOP_KEYS}

        written = write_outputs(
            repo_week_targets=synthetic_repo_week_targets,
            global_week_targets=synthetic_global_week_targets,
            diagnostics=dummy_diag,
            out_dir=out_dir,
        )

        assert written["repo_week_targets"].exists()
        assert written["global_week_targets"].exists()
        assert written["diagnostics"].exists()

        # Read back json
        with open(written["diagnostics"], "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in DIAGNOSTICS_TOP_KEYS:
            assert k in data

    def test_cli_execution_with_events_parquet(
        self,
        synthetic_raw_events: pl.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Test scripts/run_target_pipeline.py via argparse main invocation."""
        raw_parquet = tmp_path / "raw_events.parquet"
        synthetic_raw_events.write_parquet(raw_parquet)

        out_dir = tmp_path / "cli_outputs"
        argv = [
            "--events-parquet",
            str(raw_parquet),
            "--assume-full-coverage",
            "--window-start",
            "2022-01-03",
            "--window-end",
            "2022-05-16",
            "--out-dir",
            str(out_dir),
        ]

        exit_code = cli_main(argv)
        assert exit_code == 0

        assert (out_dir / "repo_week_targets.parquet").exists()
        assert (out_dir / "global_week_targets.parquet").exists()
        assert (out_dir / "diagnostics.json").exists()

    def test_parse_audit_csv_handling(self, tmp_path: Path) -> None:
        """Verify parsing of repo_identity_audit.csv into aliases and exclusions."""
        audit_file = tmp_path / "audit.csv"
        df_audit = pl.DataFrame(
            {
                "alias_name": ["old/one", "valid/repo"],
                "canonical_name": ["org/one", "valid/repo"],
                "confirmed_aliases_count": [1, 0],
                "status": ["ok", "404"],
                "repo_name": ["old/one", "valid/repo"],
            }
        )
        df_audit.write_csv(audit_file)

        df_alias, excluded = parse_audit_csv(audit_file)
        assert df_alias is not None
        assert df_alias.height == 1
        assert df_alias["alias_name"][0] == "old/one"
        assert df_alias["canonical_name"][0] == "org/one"
        assert "valid/repo" in excluded

        # Also test exact layout produced by scripts/audit_repo_identity.py
        audit_real_file = tmp_path / "audit_real.csv"
        df_real_audit = pl.DataFrame(
            {
                "repo": ["org/beta", "org/deleted"],
                "status": ["ok", "404"],
                "canonical_name": ["org/beta", ""],
                "ch_first_ts": ["2022-02-01 00:00:00", "2022-01-05 00:00:00"],
                "confirmed_aliases_count": [2, 0],
                "confirmed_aliases_detail": ["old/beta1; old/beta2", ""],
            }
        )
        df_real_audit.write_csv(audit_real_file)

        df_alias2, excluded2 = parse_audit_csv(audit_real_file)
        assert df_alias2 is not None
        assert df_alias2.height == 2
        assert set(df_alias2["alias_name"].to_list()) == {"old/beta1", "old/beta2"}
        assert set(df_alias2["canonical_name"].to_list()) == {"org/beta"}
        assert df_alias2["migrated_at"][0] == date(2022, 2, 1)
        assert excluded2 == ["org/deleted"]
