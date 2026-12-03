import json

import pytest

from repo_assistant.evals import load_golden, score_retrieval


async def test_score_retrieval_reports_rank_and_misses(toolkit):
    cases = [
        {"question": "Which project scores wildfire risk?", "expected_repo": "wildfire-feed"},
        {
            "question": "Delta Lake medallion for card payments",
            "expected_repo": "payments-lakehouse",
        },
        {"question": "wildfire risk for counties", "expected_repo": "repo-that-is-not-indexed"},
    ]
    summary = await score_retrieval(cases, toolkit)

    assert [r.rank for r in summary.results[:2]] == [1, 1]
    assert summary.results[2].rank is None
    assert summary.results[2].top_repo == "wildfire-feed"
    assert summary.hit_rate == pytest.approx(2 / 3)
    assert summary.mrr == pytest.approx(2 / 3)


def test_load_golden(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(json.dumps({"question": "q", "expected_repo": "r"}) + "\n\n")
    assert load_golden(path) == [{"question": "q", "expected_repo": "r"}]
    path.write_text("")
    with pytest.raises(ValueError):
        load_golden(path)
