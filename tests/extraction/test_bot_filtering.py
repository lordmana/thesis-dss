import polars as pl

from software_team_performance.extraction.bot_filtering import is_contributor_bot


def test_is_contributor_bot_accepts_polars_expression():
    df = pl.DataFrame(
        {"actor_login": ["alice", "dependabot[bot]", "github-actions"]}
    )

    bot_actors = df.filter(
        is_contributor_bot(pl.col("actor_login"))
    ).select(pl.col("actor_login").alias("bot_actor"))

    assert bot_actors["bot_actor"].to_list() == ["dependabot[bot]", "github-actions"]


def test_is_contributor_bot_preserves_string_behavior():
    assert is_contributor_bot("dependabot") is True
    assert is_contributor_bot("alice") is False
