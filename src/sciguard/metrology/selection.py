"""Deterministic selections with a narrow, optional physical tie-break."""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..experiments.template_registry import load_template
from ..kernel.schemas import AnalysisPlan, ExperimentFitModel, SciGuardError, SupportedFitModel
from .candidates import CandidateLedger


class SelectionBlocked(SciGuardError):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__("Structured model selection requires clarification")


class PhysicalChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: SupportedFitModel
    source: Literal["experiment_name", "experiment_context"]
    quote: str = Field(min_length=3, max_length=160)


class SelectionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    policy: Literal["1.0"] = "1.0"
    status: Literal["selected", "physics_selected", "indistinguishable", "insufficient_data", "no_eligible_model"]
    basis: Literal["shape", "same_scale_loocv_rmse", "unscored", "physical_context", "template"]
    shortlist: tuple[ExperimentFitModel, ...] = ()
    selected: ExperimentFitModel | None = None
    evidence: PhysicalChoice | None = None

    def rationale(self):
        return f"{self.selected} selected by {self.basis} (selection policy {self.policy})."


def decide(ledger: CandidateLedger, choice: PhysicalChoice | None = None, template=None) -> SelectionDecision:
    if template:
        supported = any(c.model == template.model and c.reason in {"shape_supported", "scored"}
                        for c in ledger.candidates)
        if template.model != ledger.physical_model and not supported:
            return SelectionDecision(status="no_eligible_model", basis="unscored")
        return SelectionDecision(status="selected", basis="template", shortlist=(template.model,), selected=template.model)
    shapes = [c.model for c in ledger.candidates if c.reason == "shape_supported"]
    if shapes:
        if len(shapes) != 1 or shapes[0] not in {"asymmetric_peak", "damped_sinusoid", "multi_peak_spectrum"}:
            raise ValueError("Invalid shape evidence")
        return SelectionDecision(status="selected", basis="shape", shortlist=tuple(shapes), selected=shapes[0])
    scored = ledger.ranked()
    if not scored:
        return SelectionDecision(status="insufficient_data" if ledger.n < 3 else "no_eligible_model", basis="unscored")
    # Policy 1.0 uses a relative 5% indifference band plus a floating-point floor.
    limit = scored[0].same_scale_loocv_rmse * 1.05 + ledger.numerical_floor
    tied = tuple(c.model for c in scored if c.same_scale_loocv_rmse <= limit)
    if len(tied) == 1:
        return SelectionDecision(status="selected", basis="same_scale_loocv_rmse", shortlist=tied, selected=tied[0])
    if choice and choice.model in tied:
        return SelectionDecision(status="physics_selected", basis="physical_context", shortlist=tied,
                                 selected=choice.model, evidence=choice)
    return SelectionDecision(status="indistinguishable", basis="same_scale_loocv_rmse", shortlist=tied)


def choose(ledger, semantics, ask, template=None):
    decision = decide(ledger, template=template)
    if decision.status == "indistinguishable" and semantics:
        response = ask({"channel": ledger.channel_name, "candidates": decision.shortlist,
                        "experiment_semantics": semantics})
        if response:
            try:
                choice = PhysicalChoice.model_validate(response)
            except ValueError:
                return decision
            if choice.quote.strip() == choice.quote and choice.quote in semantics.get(choice.source, ""):
                return decide(ledger, choice)
    return decision


def evidence_digest(ledgers, decisions):
    data = json.dumps([ledgers, decisions], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def audit_selection(document, result):
    raw = document.get("plan") or {}
    if not isinstance(raw, dict):
        return ["Malformed plan"]
    if (not raw.get("selection_sha256") and not raw.get("template_sha256")
            and "selection_decisions" not in document and "selection_sha256" not in result):
        return []
    try:
        plan = AnalysisPlan.model_validate(raw)
        decisions, ledgers = document["selection_decisions"], document["candidate_ledgers"]
        names = {c.channel_name for c in plan.channel_plans}
        digest = plan.compute_sha256()
        template = load_template(plan.experiment_type)
        if plan.template_sha256 != (template.digest() if template else None):
            return ["Template hash mismatch"]
        if (plan.selection_sha256 != evidence_digest(ledgers, decisions)
                or plan.selection_sha256 != result["selection_sha256"]
                or digest != document["plan_sha256"] or digest != result["plan_sha256"]
                or names != set(decisions) or names != set(ledgers) or len(names) != len(plan.channel_plans)):
            return ["Selection evidence or plan hash mismatch"]
        actual = {c["channel_name"]: c["primary_model"] for c in result["channel_results"]}
        if set(actual) != names or len(actual) != len(result["channel_results"]):
            return ["Computed channel coverage mismatch"]
        for channel in plan.channel_plans:
            name = channel.channel_name
            ledger = CandidateLedger.model_validate(ledgers[name])
            decision = SelectionDecision.model_validate(decisions[name])
            if choice := decision.evidence:
                context = result.get("experiment_semantics") or {}
                authorized = context.get(choice.source) if isinstance(context, dict) else None
                if not isinstance(authorized, str) or choice.quote not in authorized:
                    return [f"Unauthorized physical context for {name}"]
            if (ledger.channel_name != name or ledger.n != channel.valid_n or ledger.response_unit != channel.y_unit_literal
                    or decide(ledger, decision.evidence, template) != decision or channel.primary_model != decision.selected
                    or channel.rationale != decision.rationale() or actual[name] != decision.selected):
                return [f"Inconsistent model selection for {name}"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return ["Malformed selection evidence"]
    return []
