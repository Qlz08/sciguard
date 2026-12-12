import json
from unittest.mock import Mock

import pytest

from sciguard.review.reviewer import _supplement
from sciguard.review.scientific import ScientificReviewer

CLAIM = "No possible systematic error remains."


def scientific_review(quote):
    client = Mock()
    completion = Mock()
    completion.message.content = json.dumps({"verdict": "ACCEPT", "findings": [{
        "category": "systematic_error", "severity": "major", "quote": quote,
        "explanation": "An offset in the shared position scale has not been bounded.",
        "action": "State the calibration limits.",
    }]})
    client.chat.completions.create.return_value.choices = [completion]
    summary = {
        "result": {"experiment_type": "thin_lens", "private": "RAW_SENTINEL"},
        "report": "API_KEY=hidden_value\n" + "x"*8500 + "\n" + CLAIM,
        "row_count": 5,
    }
    findings = []
    ok, _ = _supplement(ScientificReviewer(client, "referee"), summary, {"raw.csv": b"PRIVATE"}, findings)
    request = client.chat.completions.create.call_args.kwargs
    assert "RAW_SENTINEL" not in repr(request) and "hidden_value" not in repr(request)
    assert "raw.csv" not in repr(request) and "independent_triplets" in repr(request)
    return ok, findings


def test_exact_evidence_and_no_arbitrary_verdict():
    ok, findings = scientific_review(CLAIM)
    assert ok and len(findings) == 1
    assert findings[0].track == "skill" and findings[0].severity == "major"
    assert CLAIM in findings[0].evidence


def test_fabricated_evidence_is_not_an_acceptance():
    ok, findings = scientific_review("This line does not exist.")
    assert not ok and not findings


def test_no_fallback_to_main_credentials(monkeypatch):
    monkeypatch.delenv("REVIEW_LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "unused")
    with pytest.raises(ValueError, match="REVIEW_LLM_API_KEY"):
        ScientificReviewer.from_env()


@pytest.mark.parametrize("endpoint", ["http://example.invalid", "https://name@example.invalid",
                                      "https://example.invalid/?secret=1", "https://example.invalid/#fragment"])
def test_endpoint_rejected_before_sdk_construction(monkeypatch, endpoint):
    monkeypatch.setenv("REVIEW_LLM_BASE_URL", endpoint)
    monkeypatch.setenv("REVIEW_LLM_API_KEY", "unused")
    monkeypatch.setenv("REVIEW_LLM_MODEL", "test-model")
    with pytest.raises(ValueError, match="HTTPS endpoint"):
        ScientificReviewer.from_env()


def test_cli_unavailable_referee_reports_deterministic_only(tmp_path, capsys):
    from sciguard.cli.main import parse_args
    from sciguard.cli.review import run_review

    args = parse_args(["review", str(tmp_path), "--scientific-review"])
    client = Mock()
    client.review.side_effect = RuntimeError("unavailable")
    assert run_review(args, client=client) == 1
    assert "Only deterministic findings" in capsys.readouterr().err
    saved = json.loads((tmp_path / "review_report.json").read_text(encoding="utf-8"))
    assert saved["reviewer_mode"] == "deterministic_only"
    client.review.assert_called_once()
