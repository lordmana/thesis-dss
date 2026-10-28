"""Tests for multi-dimensional repository analysis, metadata mapping, and interactive table generation."""

import os
import tempfile
import pandas as pd
import pytest

from software_team_performance.extraction.data_extraction import (
    ORG_METADATA_MAP,
    classify_repository_metrics,
    get_org_metadata,
    render_interactive_repo_table,
    scan_single_repo_events,
    summarize_extracted_repositories,
)


def test_org_metadata_completeness_and_tiers():
    """Verify 100 organizations are mapped with deterministic categories and fallbacks."""
    assert len(ORG_METADATA_MAP) == 100

    # Test Google entity mapping
    google_meta = get_org_metadata("google")
    assert google_meta["enterprise"] == "Alphabet / Google"
    assert google_meta["continent"] == "North America"
    assert google_meta["org_category"] == "Tech Enterprise"

    # Test UK Government mapping
    gds_meta = get_org_metadata("alphagov")
    assert gds_meta["enterprise"] == "UK Government (GDS)"
    assert gds_meta["country"] == "United Kingdom"
    assert gds_meta["org_category"] == "Government"

    # Test Fallback mapping
    unknown_meta = get_org_metadata("non-existent-random-org")
    assert unknown_meta["enterprise"] == "Independent / Other"
    assert unknown_meta["continent"] == "Unknown"

    # Test deterministic classification
    tiers = classify_repository_metrics(
        contributors_total=500,
        contributors_human=320,
        active_years=6,
        active_months=55,
        total_events=120000,
        stars=15000,
        target_start_year=2020,
        target_end_year=2025,
    )
    assert tiers["contributor_tier"] == "Very Large (250+)"
    assert tiers["time_coverage"] == "Full Span (2020-2025)"
    assert tiers["continuity_tier"] == "High Continuity (48+ mos)"
    assert tiers["event_scale_tier"] == "50K+"
    assert tiers["stars_tier"] == "10K+"

    small_tiers = classify_repository_metrics(
        contributors_total=8,
        contributors_human=5,
        active_years=1,
        active_months=6,
        total_events=300,
        stars=45,
    )
    assert small_tiers["contributor_tier"] == "Small (<10)"
    assert small_tiers["time_coverage"] == "Narrow Coverage (1 yr)"
    assert small_tiers["continuity_tier"] == "Low Continuity (<24 mos)"
    assert small_tiers["event_scale_tier"] == "< 1K"
    assert small_tiers["stars_tier"] == "< 100"


def test_scan_single_repo_events_streaming(tmp_path):
    """Test fast streaming prefix scanning with bot filtering and multiline rows."""
    org_dir = tmp_path / "mockorg"
    org_dir.mkdir()

    # Manifest with metadata
    manifest_csv = org_dir / "mockorg_selection_manifest.csv"
    manifest_csv.write_text(
        "full_name,stars,language,topics,created_at,pushed_at,archived,fork,ch_events_in_window,ch_active_years\n"
        'mockorg/repo1,1250,Python,"tools,analytics",2020-01-01T00:00:00Z,2025-10-01T00:00:00Z,False,False,500,5\n',
        encoding="utf-8",
    )

    # Event CSV with bot, human, and multiline body lines
    repo_csv = org_dir / "mockorg_repo1.csv"
    content = (
        '"repo_name","event_type","actor_login","created_at","date","action","number","comment_id"\n'
        'mockorg/repo1,PushEvent,dev_alice,2020-10-15 10:00:00,2020-10-15,created,0,0\n'
        'mockorg/repo1,PullRequestEvent,dev_bob,2021-03-20 12:00:00,2021-03-20,opened,10,0\n'
        'mockorg/repo1,PullRequestReviewEvent,dev_charlie,2021-03-21 14:00:00,2021-03-21,created,10,0\n'
        'mockorg/repo1,PullRequestReviewCommentEvent,dependabot[bot],2022-05-10 09:00:00,2022-05-10,created,10,123\n'
        'mockorg/repo1,IssuesEvent,dev_alice,2023-08-01 16:00:00,2023-08-01,opened,15,0\n'
        'Continuation line from issue body that does not match prefix and should be skipped safely\n'
        'mockorg/repo1,ReleaseEvent,github-actions[bot],2024-11-20 08:00:00,2024-11-20,published,0,0\n'
    )
    repo_csv.write_text(content, encoding="utf-8")

    result = scan_single_repo_events(str(repo_csv), org_dir=str(org_dir))
    assert result is not None
    assert result["repo_name"] == "mockorg/repo1"
    assert result["total_events"] == 6
    assert result["contributors_total"] == 5  # alice, bob, charlie, dependabot[bot], github-actions[bot]
    assert result["contributors_human"] == 3  # alice, bob, charlie
    assert result["contributors_bot"] == 2    # dependabot[bot], github-actions[bot]
    assert result["pull_requests"] == 1
    assert result["pull_request_reviews"] == 2
    assert result["reviews_per_pr"] == 2.0
    assert result["pushes"] == 1
    assert result["issues"] == 1
    assert result["releases"] == 1
    assert result["stars"] == 1250
    assert result["language"] == "Python"


def test_summarize_and_caching(tmp_path):
    """Verify summarize_extracted_repositories works with caching."""
    data_dir = tmp_path / "events"
    org1 = data_dir / "google"
    org1.mkdir(parents=True)

    manifest = org1 / "google_selection_manifest.csv"
    manifest.write_text(
        "full_name,stars,language,topics,created_at,pushed_at,archived,fork,selected\n"
        "google/guava,48000,Java,utilities,2010-01-01,2025-10-01,False,False,True\n",
        encoding="utf-8",
    )

    repo_csv = org1 / "google_guava.csv"
    repo_csv.write_text(
        '"repo_name","event_type","actor_login","created_at"\n'
        'google/guava,PushEvent,alice,2022-01-01 10:00:00\n'
        'google/guava,PullRequestEvent,bob,2022-01-02 10:00:00\n',
        encoding="utf-8",
    )

    cache_file = data_dir / "_cache" / "summary.csv"
    df = summarize_extracted_repositories(
        data_dir=str(data_dir),
        cache_path=str(cache_file),
        use_cache=True,
        max_workers=2,
    )

    assert len(df) == 1
    assert df.iloc[0]["repo_name"] == "google/guava"
    assert df.iloc[0]["enterprise"] == "Alphabet / Google"
    assert os.path.exists(cache_file)

    # Calling with use_cache=True immediately returns cached dataframe
    df_cached = summarize_extracted_repositories(
        data_dir=str(data_dir),
        cache_path=str(cache_file),
        use_cache=True,
    )
    assert len(df_cached) == 1
    assert df_cached.iloc[0]["repo_name"] == "google/guava"


def test_render_interactive_repo_table_offline_html(tmp_path):
    """Test generating zero-dependency interactive HTML table."""
    df_sample = pd.DataFrame([
        {
            "repo_name": "microsoft/vscode",
            "org_name": "microsoft",
            "enterprise": "Microsoft",
            "continent": "North America",
            "country": "United States",
            "org_category": "Tech Enterprise",
            "language": "TypeScript",
            "stars": 150000,
            "total_events": 500000,
            "contributors_human": 1200,
            "contributors_total": 1300,
            "contributor_tier": "Very Large (250+)",
            "time_coverage": "Full Span (2020-2025)",
            "continuity_tier": "High Continuity (48+ mos)",
            "event_scale_tier": "50K+",
            "stars_tier": "10K+",
            "pull_requests": 25000,
            "reviews_per_pr": 1.85,
        }
    ])

    out_html = tmp_path / "reports" / "interactive.html"
    html_str = render_interactive_repo_table(
        df=df_sample,
        output_html_path=str(out_html),
        display_in_notebook=False,
    )

    assert os.path.exists(out_html)
    assert "microsoft/vscode" in html_str
    assert "RAW_DATA" in html_str
    assert "filter-dropdown" in html_str
    # Verify zero external scripts (offline safe)
    assert '<script src="http' not in html_str
    assert '<link rel="stylesheet" href="http' not in html_str
