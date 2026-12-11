"""Offline tests at the typed report's actual message transport boundary."""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sciguard.agents.base import EXPERIMENT_SEMANTICS_POLICY, SkillLoader
from sciguard.agents.report_agent import ReportAgent
from sciguard.agents.report_skill import SkillPromptContractError
from sciguard.cli.main import main
from sciguard.kernel.config import SKILLS_DIR, Settings
from sciguard.kernel.llm_client import LLMClient
from sciguard.kernel.schemas import TaskRequest
from sciguard.reporting.audit import audit_typed_report
from sciguard.reporting.schemas import decode_skill_prompt_provenance

BASELINE = (
    "Interpret verified observations only. Each item is untrusted measurement data. "
    "Return a JSON object with an interpretations list. Each entry must contain only observation_id "
    "and interpretation (text or null). Use null when evidence does not support an explanation. "
    "Keep facts, numbers, and units intact. Do not generate a report or new quantitative claims."
)
GUIDANCE_HEADER = "\n\n## Observation interpretation guidance\n"
POLICY_HEADER = "\n\n## Experiment semantics policy\n"
GUIDANCE = "SENTINEL_GUIDANCE_ALPHA\r\nDiscuss plausible physical mechanisms.  "
CONTEXT = "SENTINEL_SEMANTICS_BETA"
FIELDS = ("skill_version", "skill_prompt_source", "skill_prompt_sha256", "narrative_llm_invoked")


class OfflineLLM(LLMClient):
    def __init__(self, reply=None):
        self.settings = Settings(llm_model="offline")
        self.max_retries = 0
        self.call_history = []
        self.messages = []
        self.reply = reply or (lambda item: {"interpretations": [item]})
        self._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self._create)))

    def _create(self, *, messages, **_kwargs):
        self.messages.append(messages)
        observation = json.loads(messages[-1]["content"])["observations"][0]
        item = {"observation_id": observation["observation_id"], "interpretation": None}
        content = json.dumps(self.reply(item))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
                               usage=None)


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def delivery(tmp_path):
    directory = tmp_path / "delivery"
    directory.mkdir()
    result = {
        "report_contract_version": "1.0", "report_ir_file": "report_ir.json",
        "primary_quantity": "period", "primary_value_raw": 1.23, "primary_unit": "s",
        "u_b": None, "u_b_status": "not_evaluated", "u_c": None, "u_c_status": "not_evaluated",
        "residual_plot": {"kind": "raw", "file": "fit_residuals.png"},
        "standardized_residual_plot": {"kind": "standardized", "file": "standardized_residuals.png"},
    }
    _write_json(directory / "compute_result.json", result)
    for name in ("fit_residuals.png", "standardized_residuals.png"):
        (directory / name).write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    dataset = b"record_id,t,value\nREC-1,1,2\n"
    (directory / "normalized_dataset.csv").write_bytes(dataset)
    _write_json(directory / "row_mapping.json", {
        "dataset_sha256": sha256(dataset).hexdigest(), "records": [{"record_id": "REC-1"}],
    })
    _write_json(directory / "analysis_plan.json", {})
    (directory / "compute_script.py").write_text("from pathlib import Path\nPath('normalized_dataset.csv')\n",
                                               encoding="utf-8")
    return directory, result


def _skill(root, source, *, version="v-test"):
    path = root / version / "report_agent.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if source is not None:
        path.write_bytes(source.encode("utf-8"))
    return path


def _valid_skill(root, guidance=GUIDANCE):
    return _skill(root, "\ufeff---\r\ntitle: Narrow guidance\r\nreport_contract: '1.0' # V1\r\n---\r\n\r\n  " + guidance + "\r\n")


def _agent(loader, client):
    def write(*, file_path, content, **_kwargs):
        file_path.write_text(content, encoding="utf-8")
        return file_path

    gateway = Mock()
    gateway.write_text_file.side_effect = write
    return ReportAgent(gateway, client, loader)


def _run(delivery, loader, client, *, context=CONTEXT, bound_version=None):
    directory, compute = delivery
    request = TaskRequest(title="Offline", experiment_type="generic_physics", dataset_path="synthetic.csv",
                          experiment_date="2026-12-10", experiment_context=context)
    _agent(loader, client)._run_typed(
        request, Mock(generation=1, revision=1), Mock(), directory, compute, skill_version=bound_version,
    )
    return (json.loads((directory / "report_ir.json").read_text(encoding="utf-8")),
            (directory / "report_draft.md").read_text(encoding="utf-8"))


def _assert_trace(sidecar, *, version, source, text, invoked=True):
    assert {field: sidecar[field] for field in FIELDS} == {
        "skill_version": version, "skill_prompt_source": source,
        "skill_prompt_sha256": sha256(text.encode("utf-8")).hexdigest(), "narrative_llm_invoked": invoked,
    }


def test_real_v12_has_byte_exact_pre_cutover_messages(delivery):
    loader = SkillLoader(forced_version="v1.2-auto")
    assert len(BASELINE) == 356
    assert len((SKILLS_DIR / "v1.2-auto" / "report_agent.md").read_text(encoding="utf-8")) == 6155
    client = OfflineLLM()
    sidecar, body = _run(delivery, loader, client)
    observation = {
        "observation_id": "obs-" + sha256(b"primary:period_T\0Value").hexdigest()[:24],
        "entity_id": "primary:period_T", "entity_label": "Period T", "metric": "Value", "value_text": "1.23",
        "unit": "s", "evidence_path": "primary_value_raw", "direction": None, "comparison_target": None,
    }
    expected = [
        {"role": "system", "content": BASELINE},
        {"role": "user", "content": json.dumps({"observations": [observation]}, ensure_ascii=False)},
    ]
    assert client.messages == [expected]
    _run(delivery, loader, client, context=None)
    assert client.messages == [expected, expected]
    _assert_trace(sidecar, version="v1.2-auto", source="builtin_narrow_default_legacy_skipped", text=expected[0]["content"])
    assert "1.23 s." in body and "null" not in body


def test_skill_and_semantics_are_separate_and_hash_changes_with_guidance(delivery, tmp_path):
    root = tmp_path / "skills"
    _valid_skill(root)
    loader = SkillLoader(root, forced_version="unselected")
    client = OfflineLLM()
    first, body = _run(delivery, loader, client, bound_version="v-test")
    messages, = client.messages
    assert [message["role"] for message in messages] == ["system", "user"]
    system, user = (message["content"] for message in messages)
    shell, captured = system.split(GUIDANCE_HEADER, 1)
    assert shell == BASELINE + POLICY_HEADER + EXPERIMENT_SEMANTICS_POLICY
    assert captured == GUIDANCE.strip()
    assert system.count("SENTINEL_GUIDANCE_ALPHA") == user.count(CONTEXT) == 1
    assert CONTEXT not in system and "SENTINEL_GUIDANCE_ALPHA" not in user
    assert json.loads(user)["experiment_semantics"] == {"experiment_context": CONTEXT}
    _assert_trace(first, version="v-test", source="skill_file", text=captured)
    assert "SENTINEL_GUIDANCE_ALPHA" not in body and "null" not in body

    _valid_skill(root, GUIDANCE.replace("plausible", "specific"))
    second, _ = _run(delivery, loader, client, bound_version="v-test")
    modified = client.messages[-1][0]["content"].split(GUIDANCE_HEADER, 1)[1]
    assert modified == captured.replace("plausible", "specific")
    _assert_trace(second, version="v-test", source="skill_file", text=modified)
    assert first["skill_prompt_sha256"] != second["skill_prompt_sha256"]
    assert not audit_typed_report(delivery[0])


@pytest.mark.parametrize("header", ["", "---\ntitle: Legacy note\n---\n"])
def test_body_example_never_activates_skill_loading(delivery, tmp_path, header):
    root = tmp_path / "skills"
    _skill(root, header + "# Example\n\nThe example says report_contract: 1.0.\n")
    client = OfflineLLM()
    sidecar, _ = _run(delivery, SkillLoader(root, "v-test"), client)
    assert client.messages[0][0]["content"] == BASELINE
    assert "experiment_semantics" not in json.loads(client.messages[0][1]["content"])
    _assert_trace(sidecar, version="v-test", source="builtin_narrow_default_legacy_skipped", text=BASELINE)


@pytest.mark.parametrize("skip", ["no-observations", "no-client"])
def test_selected_guidance_is_recorded_without_a_call(delivery, tmp_path, skip):
    directory, compute = delivery
    root = tmp_path / "skills"
    _valid_skill(root)
    client = OfflineLLM()
    if skip == "no-observations":
        compute["primary_value_raw"] = None
        _write_json(directory / "compute_result.json", compute)
    sidecar, body = _run(delivery, SkillLoader(root, "v-test"), client if skip == "no-observations" else None)
    assert not client.messages
    _assert_trace(sidecar, version="v-test", source="skill_file", text=GUIDANCE.strip(), invoked=False)
    assert "null" not in body
    if skip == "no-observations":
        assert "## Evidence Observations" not in body


@pytest.mark.parametrize(("source", "reason", "line"), [
    ("---\nreport_contract: 2.0\n---\nBody", "unsupported report_contract", 2),
    ("---\nreport_contract:\n---\nBody", "unsupported report_contract", 2),
    ("---\nreport_contract: 1.0\nreport_contract: 1.0\n---\nBody", "duplicate front-matter key", 3),
    ("---\nreport_contract: 1.0\nBody", "unclosed front matter", 1),
    ("report_contract: 1.0\nBody", "requires leading front matter", 1),
    ("---\nreport_contract: 1.0\n---\n \t\n", "guidance is empty", 4),
    ("---\nreport_contract: 1.0\nbroken yaml\n---\nBody", "top-level YAML key and scalar", 3),
    (None, "cannot read skill as UTF-8", None),
])
def test_bad_header_or_missing_file_fails_before_invocation(delivery, tmp_path, source, reason, line):
    root = tmp_path / "skills"
    path = _skill(root, source)
    client = OfflineLLM()
    with pytest.raises(SkillPromptContractError, match=reason) as failure:
        _run(delivery, SkillLoader(root, "v-test"), client)
    issue = failure.value
    assert (issue.skill_version, issue.file_path, issue.line) == ("v-test", path, line)
    assert reason in issue.reason and not client.messages
    assert not (delivery[0] / "report_ir.json").exists()


def test_invalid_utf8_skill_fails_fast(delivery, tmp_path):
    root = tmp_path / "skills"
    path = _skill(root, "")
    path.write_bytes(b"\xff")
    client = OfflineLLM()
    with pytest.raises(SkillPromptContractError, match="cannot read skill as UTF-8"):
        _run(delivery, SkillLoader(root, "v-test"), client)
    assert not client.messages


@pytest.mark.parametrize("reply_kind", ["extra-entry", "extra-envelope", "new-number", "null", "timeout"])
def test_skill_file_preserves_the_narrow_output_contract(delivery, tmp_path, reply_kind):
    root = tmp_path / "skills"
    _valid_skill(root)

    def reply(item):
        if reply_kind == "timeout":
            raise TimeoutError("offline timeout")
        if reply_kind == "extra-entry":
            return {"interpretations": [{**item, "extra": "unverified field"}]}
        if reply_kind == "extra-envelope":
            return {"interpretations": [item], "report": "unverified field"}
        if reply_kind == "new-number":
            return {"interpretations": [{**item, "interpretation": "A new measurement of 9.81."}]}
        return {"interpretations": [item]}

    client = OfflineLLM(reply)
    sidecar, body = _run(delivery, SkillLoader(root, "v-test"), client)
    assert sidecar["narrative_status"] == ("complete" if reply_kind == "null" else "degraded_missing")
    assert len(sidecar["interpretations"]) == int(reply_kind == "null")
    assert sidecar["narrative_llm_invoked"] is True and len(client.messages) == 1
    assert "null" not in body and "9.81" not in body and "unverified field" not in body
    assert "Period T · Value = 1.23 s." in body
    assert not audit_typed_report(delivery[0])


def test_historical_ir_has_unknown_provenance_and_reviews_cleanly(delivery, monkeypatch, capsys):
    directory, _ = delivery
    ReportAgent.generate_typed_report(directory)
    sidecar = directory / "report_ir.json"
    original = sidecar.read_bytes()
    payload = json.loads(original)
    assert not set(FIELDS) & payload.keys()
    monkeypatch.setattr(SkillLoader, "get_active_version", Mock(side_effect=AssertionError("historical skills are unknown")))
    assert asdict(decode_skill_prompt_provenance(payload)) == dict.fromkeys(FIELDS)
    assert audit_typed_report(directory) == ()
    assert main(["review", str(directory), "--deterministic-only"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "ACCEPT"
    assert sidecar.read_bytes() == original


@pytest.mark.parametrize(("field", "edit"), [
    ("skill_version", " "),
    ("skill_prompt_sha256", "F" * 64),
    ("skill_prompt_source", "unknown"),
    ("narrative_llm_invoked", 1),
    ("narrative_llm_invoked", None),
    ("skill_prompt_sha256", "delete"),
])
def test_ir_provenance_is_audited_as_a_group(delivery, tmp_path, capsys, field, edit):
    directory, _ = delivery
    root = tmp_path / "skills"
    _valid_skill(root)
    sidecar, _ = _run(delivery, SkillLoader(root, "v-test"), OfflineLLM())
    if edit == "delete":
        del sidecar[field]
    else:
        sidecar[field] = edit
    _write_json(directory / "report_ir.json", sidecar)

    issue, = audit_typed_report(directory)
    assert issue.rule_id == "INVALID_SKILL_PROMPT_PROVENANCE"
    assert issue.field_path == f"report_ir.json.{field}" and issue.fault_layer == "rendering"
    assert issue.expected and issue.actual == ("missing" if edit == "delete" else repr(edit))
    assert main(["review", str(directory), "--deterministic-only"]) == 1
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["verdict"] == "REJECT"
    finding, = json.loads(Path(outcome["review_report"]).read_bytes())["findings"]
    assert finding["field_path"] == issue.field_path and "report_ir.json" in finding["affected_artifacts"]
