import warnings

import pandas as pd
import pytest

from software_team_performance.extraction.text_analyzing import (
    calculate_team_cognitive_convergence,
    detect_bot_and_template_noise,
    evaluate_code_entity_fragmentation,
)


def test_detect_bot_and_template_noise_rejects_invalid_user_regex():
    df = pd.DataFrame({"text": ["hello world"], "contributor": ["alice"]})

    with pytest.raises(ValueError, match="Invalid regex pattern"):
        detect_bot_and_template_noise(
            df,
            text_col="text",
            custom_template_patterns=["["],
        )


def test_evaluate_code_entity_fragmentation_warns_when_remote_tokenizer_disabled():
    df = pd.DataFrame({"text": ["extractTeamFeatures_v2 and BuildPipeline"]})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = evaluate_code_entity_fragmentation(
            df,
            text_col="text",
            hf_tokenizer_name="microsoft/codebert-base",
        )

    assert result["tokenizer_used"] == "Heuristic Camel/Snake Splitter"
    assert any("Remote tokenizer loading is disabled by default" in str(w.message) for w in caught)


def test_calculate_team_cognitive_convergence_runs_for_multiple_contributors():
    df = pd.DataFrame(
        {
            "text": [
                "add user login api",
                "add user login api",
                "fix db connection pool",
                "fix db connection pool",
            ],
            "contributor": ["alice", "alice", "bob", "bob"],
            "repo": ["team-a", "team-a", "team-a", "team-a"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-02", "2024-01-04"]),
        }
    )

    result = calculate_team_cognitive_convergence(
        df,
        text_col="text",
        actor_col="contributor",
        team_col="repo",
        time_col="date",
        window="1W",
        min_tokens_per_actor=2,
    )

    assert not result.empty
    assert {"team", "window_start", "active_contributors"}.issubset(result.columns)
