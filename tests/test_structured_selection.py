from unittest.mock import Mock

import pytest

from sciguard.agents.modeling_planner import ModelingPlannerAgent
from sciguard.kernel.engine import SciGuardEngine
from sciguard.metrology.selection import SelectionBlocked, audit_selection


def run(tmp_path, llm, response, **kwargs):
    data = tmp_path / "input.csv"
    data.write_text("mass_kg,reading_mm\n" + "".join(f"{i},{response(i)}\n" for i in range(8)))
    engine = SciGuardEngine(prepare_only=True, extra_read_roots=[tmp_path])
    planner = ModelingPlannerAgent(engine.gateway, llm)
    return planner.plan("generic_physics", data, structured_planning=True, **kwargs)


def test_unambiguous_decision_no_llm(tmp_path):
    llm = Mock()
    plan, probe, validation = run(tmp_path, llm, lambda i: 2**i)
    assert validation.valid and plan.channel_plans[0].primary_model == "exponential_decay_growth"
    llm.chat_json.assert_not_called()
    digest = plan.compute_sha256()
    doc = {"plan": plan.model_dump(mode="json"), "plan_sha256": digest,
           "selection_decisions": probe["selection_decisions"], "candidate_ledgers": probe["candidate_ledgers"]}
    result = {"plan_sha256": digest, "selection_sha256": plan.selection_sha256,
              "channel_results": doc["plan"]["channel_plans"]}
    assert not audit_selection(doc, result)
    doc["selection_decisions"]["reading_mm"]["selected"] = "linear"
    assert audit_selection(doc, result)
    del doc["selection_decisions"]
    assert audit_selection(doc, result)


def test_perfect_linear_nested_models_abstain_without_context(tmp_path):
    llm = Mock()
    with pytest.raises(SelectionBlocked) as exc:
        run(tmp_path, llm, lambda i: 3*i + 1)
    llm.chat_json.assert_not_called()
    d = exc.value.evidence["selection_decisions"]["reading_mm"]
    assert d["status"] == "indistinguishable" and d["selected"] is None
    assert set(d["shortlist"]) == {"linear", "polynomial_deg2", "polynomial_deg3"}


@pytest.mark.parametrize("model, quote", [
    ("linear", "Hooke's law"), ("linear", "invented"), ("power_law", "Hooke's law"),
])
def test_tiebreak_constrained_to_shortlist_and_authorized_evidence(tmp_path, model, quote):
    llm = Mock()
    llm.chat_json.return_value = ({"model": model, "quote": quote, "source": "experiment_context"}, None)

    def task():
        return run(tmp_path, llm, lambda i: 3*i + 1, experiment_context="Hooke's law applies")

    if model != "linear" or quote == "invented":
        with pytest.raises(SelectionBlocked):
            task()
    else:
        plan, probe, validation = task()
        assert validation.valid and plan.channel_plans[0].primary_model == "linear"
        assert probe["selection_decisions"]["reading_mm"]["status"] == "physics_selected"
        document = {**probe, "plan": plan.model_dump(mode="json"), "plan_sha256": plan.compute_sha256()}
        result = {"plan_sha256": plan.compute_sha256(), "selection_sha256": plan.selection_sha256,
                  "channel_results": document["plan"]["channel_plans"]}
        assert audit_selection(document, result)
        result["experiment_semantics"] = {"experiment_context": "Hooke's law applies"}
        assert not audit_selection(document, result)
    llm.chat_json.assert_called_once()
