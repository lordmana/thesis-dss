from unittest.mock import Mock

import pandas as pd

from software_team_performance.extraction import bot_verifying


def _response(status_code, *, data=None, headers=None):
    response = Mock()
    response.status_code = status_code
    response.headers = headers or {}
    response.json.return_value = data
    return response


def _mock_cache(monkeypatch, initial=None):
    cache = dict(initial or {})
    monkeypatch.setattr(bot_verifying, "load_cache", lambda: cache)
    monkeypatch.setattr(bot_verifying, "save_cache", lambda saved: None)
    monkeypatch.setattr(bot_verifying.time, "sleep", lambda _: None)
    return cache


def test_verifies_bot_user_and_organization_types(monkeypatch):
    _mock_cache(monkeypatch)
    responses = [
        _response(200, data={"type": "Bot", "bio": "automation"}),
        _response(200, data={"type": "User"}),
        _response(200, data={"type": "Organization"}),
    ]
    monkeypatch.setattr(bot_verifying.requests, "get", Mock(side_effect=responses))

    result = bot_verifying.verify_github_users(["ci-bot", "alice", "org"])

    assert result["is_verified_bot"].tolist() == [True, False, False]
    assert result["is_non_human"].tolist() == [True, False, True]
    assert result["verification_status"].tolist() == ["Verified"] * 3


def test_unknown_results_are_not_classified_as_human_or_bot(monkeypatch):
    _mock_cache(monkeypatch)
    monkeypatch.setattr(
        bot_verifying.requests,
        "get",
        Mock(side_effect=[
            _response(404),
            _response(500),
        ]),
    )

    result = bot_verifying.verify_github_users(["missing[bot]", "alice"])

    assert not result["exists"].iloc[0]
    assert pd.isna(result["exists"].iloc[1])
    assert result["is_verified_bot"].isna().all()
    assert result["is_non_human"].isna().all()
    assert result["verification_status"].tolist() == ["NotFound", "HTTP_500"]


def test_rate_limit_retries_without_dropping_the_username(monkeypatch):
    _mock_cache(monkeypatch)
    monkeypatch.setattr(
        bot_verifying.requests,
        "get",
        Mock(side_effect=[
            _response(429, headers={"Retry-After": "1"}),
            _response(200, data={"type": "Bot"}),
        ]),
    )

    result = bot_verifying.verify_github_users(["ci-bot"])

    assert result["username"].tolist() == ["ci-bot"]
    assert result.loc[0, "is_verified_bot"]
    assert result.loc[0, "verification_status"] == "Verified"


def test_legacy_cache_uses_only_successfully_verified_accounts(monkeypatch):
    cache = _mock_cache(
        monkeypatch,
        {
            "cached-bot": {
                "username": "cached-bot",
                "exists": True,
                "github_type": "Bot",
                "is_verified_bot": True,
            },
            "cached-error": {
                "username": "cached-error",
                "exists": None,
                "github_type": "Error_500",
                "is_verified_bot": False,
            },
        },
    )
    request = Mock(return_value=_response(200, data={"type": "User"}))
    monkeypatch.setattr(bot_verifying.requests, "get", request)

    result = bot_verifying.verify_github_users(["cached-bot", "cached-error"])

    assert request.call_count == 1
    assert result["is_verified_bot"].tolist() == [True, False]
    assert result["is_non_human"].tolist() == [True, False]
    assert cache["cached-error"]["github_type"] == "User"


def test_invalid_and_duplicate_names_preserve_one_result_per_input(monkeypatch):
    _mock_cache(monkeypatch)
    request = Mock(return_value=_response(200, data={"type": "User"}))
    monkeypatch.setattr(bot_verifying.requests, "get", request)

    result = bot_verifying.verify_github_users([None, " ", "alice", "alice"])

    assert len(result) == 4
    assert result["verification_status"].tolist() == [
        "InvalidInput", "InvalidInput", "Verified", "Verified"
    ]
    assert request.call_count == 1
