"""The offline V1 reporting contract and evidence-scoped interpretation checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal, get_args

Number = int | float
UncertaintyState = Literal["not_evaluated", "evaluated", "legacy_unspecified"]
FaultLayer = Literal["computation", "fact_mapping", "rendering", "interpretation"]
REPORT_IR = "report_ir.json"
REPORT_CONTRACT_VERSION = "1.0"
REPORT_MARKER = "<!-- sciguard:report-ir:v1 -->"


@dataclass(frozen=True)
class ContractViolation:
    rule_id: str
    entity_id: str
    field_path: str
    expected: str
    actual: str
    fault_layer: FaultLayer


class ReportContractError(ValueError):
    def __init__(self, violations: tuple[ContractViolation, ...]):
        self.violations = violations
        super().__init__("; ".join(
            f"{item.rule_id} [{item.fault_layer}] {item.entity_id} at {item.field_path}: "
            f"expected {item.expected}, got {item.actual}" for item in violations
        ))


@dataclass(frozen=True)
class QuantityFact:
    entity_id: str
    role: Literal["primary_fit", "derived_quantity"]
    label: str
    value: Number | None
    unit: str
    value_path: str
    u_a: Number | None
    u_b: Number | None
    u_b_status: str | None
    u_c: Number | None
    uncertainty_state: UncertaintyState
    uncertainty_path: str
    entity_key: str | None = None
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlotArtifactFact:
    entity_id: str
    declared_kind: Literal["raw", "standardized"]
    filename: str
    expected_label: str
    file_exists: bool
    file_nonempty: bool
    sha256: str | None
    field_path: str


@dataclass(frozen=True)
class MethodDeviationFact:
    entity_id: str
    clause_id: str
    prescribed_method: str
    actual_method: str
    rationale: str
    field_path: str


@dataclass(frozen=True)
class MetricValue:
    metric: str
    value: Number
    unit: str
    evidence_path: str


@dataclass(frozen=True)
class PeakFact:
    entity_key: str
    identity_status: Literal["initial", "matched", "undetermined"]
    metrics: tuple[MetricValue, ...]


@dataclass(frozen=True)
class ChannelMetricFact:
    entity_id: str
    channel_name: str
    metrics: tuple[MetricValue, ...]
    figure_caption: str
    smoothing_method: str
    entity_key: str | None = None
    primary_model: str = ""
    peaks: tuple[PeakFact, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportSectionFact:
    heading: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class RankingEntry:
    entity_key: str
    channel_name: str
    rmse: Number | None


@dataclass(frozen=True)
class RankingGroup:
    input_unit: str
    measurand: str
    validation_count: int
    validation_range: tuple[Number, ...]
    cv_split: str
    channels: tuple[RankingEntry, ...]
    ranked_keys: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RankingFact:
    mode: str
    preconditions: tuple[tuple[str, bool], ...]
    groups: tuple[RankingGroup, ...]


@dataclass(frozen=True)
class TypedFactBundle:
    quantities: tuple[QuantityFact, ...]
    plots: tuple[PlotArtifactFact, ...]
    deviations: tuple[MethodDeviationFact, ...]
    channels: tuple[ChannelMetricFact, ...]
    violations: tuple[ContractViolation, ...] = ()
    version: str | None = None
    sections: tuple[ReportSectionFact, ...] = ()
    ranking: RankingFact | None = None


@dataclass(frozen=True)
class ObservationItem:
    observation_id: str
    entity_id: str
    entity_label: str
    metric: str
    value_text: str
    unit: str
    evidence_path: str
    direction: Literal["increase", "decrease", "deviation", "baseline"] | None = None
    comparison_target: str | None = None


@dataclass(frozen=True)
class ObservationInterpretation:
    observation_id: str
    interpretation: str | None


SkillPromptSource = Literal["skill_file", "builtin_narrow_default_legacy_skipped"]


@dataclass(frozen=True)
class SkillPromptProvenance:
    skill_version: str | None = None
    skill_prompt_source: SkillPromptSource | None = None
    skill_prompt_sha256: str | None = None
    narrative_llm_invoked: bool | None = None


def decode_skill_prompt_provenance(sidecar: dict) -> SkillPromptProvenance:
    """Read the optional flat group. An absent group preserves an unknown historical origin."""
    version = sidecar.get("skill_version")
    source = sidecar.get("skill_prompt_source")
    digest = sidecar.get("skill_prompt_sha256")
    invoked = sidecar.get("narrative_llm_invoked")
    sources = get_args(SkillPromptSource)
    contract = (
        ("skill_version", isinstance(version, str) and bool(version.strip()), "nonempty string"),
        ("skill_prompt_source", source in sources, " or ".join(sources)),
        ("skill_prompt_sha256", isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest)),
         "64 lowercase hexadecimal characters"),
        ("narrative_llm_invoked", type(invoked) is bool, "boolean"),
    )
    if not any(field in sidecar for field, _, _ in contract):
        return SkillPromptProvenance()
    issues = tuple(
        ContractViolation(
            "INVALID_SKILL_PROMPT_PROVENANCE", "report", f"{REPORT_IR}.{field}", expected,
            repr(sidecar[field]) if field in sidecar else "missing", "rendering",
        )
        for field, valid, expected in contract if not valid
    )
    if issues:
        raise ReportContractError(issues)
    return SkillPromptProvenance(version, source, digest, invoked)


@dataclass(frozen=True)
class ReportIR:
    facts: TypedFactBundle
    observations: tuple[ObservationItem, ...]
    interpretations: tuple[ObservationInterpretation, ...] = ()
    narrative_status: Literal["complete", "degraded_missing"] = "complete"
    narrative_warning: NarrativeWarning | None = None
    provenance: SkillPromptProvenance = SkillPromptProvenance()


@dataclass(frozen=True)
class NarrativeWarning:
    code: str
    message: str


NARRATIVE_WARNINGS = {
    "INTERPRETER_UNAVAILABLE": "Observation interpretation was unavailable. The report contains verified facts.",
    "INTERPRETER_INVALID": "No valid observation interpretation was returned. The report contains verified facts.",
}


def finite_number(value: object) -> Number | None:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


_NUMERAL = r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
_NUMBER = re.compile(rf"(?<![\d.]){_NUMERAL}", re.IGNORECASE)
_NEGATED_VALUE = re.compile(rf"\b(?:is|was|equals?)\s+not\s+{_NUMERAL}", re.IGNORECASE)
_DENIAL = re.compile(
    r"\b(?:no (?:measured |observed )?(?:peak|error|deviation)|"
    r"(?:did|does) not (?:increase|decrease)|(?:is|was) (?:zero|not (?:observed|measured|evaluated|present)))\b"
    r"|(?:未测得|没有)(?:峰值|误差|偏差)|(?:并未|没有)(?:上升|下降)",
    re.IGNORECASE,
)


def _numbers(text: str) -> set[Decimal | str]:
    numbers: set[Decimal | str] = set()
    for token in _NUMBER.findall(text):
        try:
            numbers.add(Decimal(token.replace("−", "-")))
        except InvalidOperation:
            numbers.add(token)
    return numbers


def validate_interpretations(
    observations: tuple[ObservationItem, ...], interpretations: tuple[ObservationInterpretation, ...],
) -> tuple[ContractViolation, ...]:
    by_id = {item.observation_id: item for item in observations}
    seen = set()
    violations = []
    for item in interpretations:
        identifier, prose = item.observation_id, item.interpretation
        observation = by_id.get(identifier)
        path = f"interpretations[{identifier}]"
        if observation is None or identifier in seen:
            rule = "UNKNOWN_OBSERVATION_ID" if observation is None else "DUPLICATE_OBSERVATION_ID"
            violations.append(ContractViolation(rule, observation.entity_id if observation else identifier,
                                                path, "one interpretation per registered observation", identifier,
                                                "interpretation"))
        elif prose is not None and not isinstance(prose, str):
            violations.append(ContractViolation("INVALID_INTERPRETATION", observation.entity_id, path,
                                                "text or null", type(prose).__name__, "interpretation"))
        elif prose and prose.strip():
            allowed = _numbers(f"{observation.value_text} {observation.unit} {observation.comparison_target or ''}")
            zero = _numbers(observation.value_text) == {Decimal(0)}
            contradiction = any(
                (word := match[0].casefold()).endswith(("increase", "上升")) and observation.direction == "increase"
                or word.endswith(("decrease", "下降")) and observation.direction == "decrease"
                or word.endswith("zero") and not zero
                or word.startswith("no ") and any(metric in observation.metric.casefold()
                                                  for metric in ("peak", "error", "deviation")) and not zero
                or word.startswith(("没有", "未测得")) and word[-2:] in observation.metric and not zero
                or word.endswith(("observed", "measured", "evaluated", "present"))
                for match in _DENIAL.finditer(prose)
            )
            if _numbers(prose) - allowed or contradiction or _NEGATED_VALUE.search(prose):
                violations.append(ContractViolation("INTERPRETATION_FACT_CONFLICT", observation.entity_id,
                                                    observation.evidence_path, observation.value_text, prose,
                                                    "interpretation"))
        seen.add(identifier)
    return tuple(violations)
