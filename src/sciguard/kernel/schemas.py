"""Pydantic v2 structured contracts, enums, and domain exceptions for SciGuard."""

from __future__ import annotations

import hashlib
import hmac
import json
import unicodedata
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Annotated, Any, Literal, Self
from uuid import uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

InstrumentMetadataPolicy = Literal["strict_ledger", "external_bundle_ledger", "user_supplied", "data_only_no_ledger"]
TableRole = Literal[
    "static_params",
    "repeat_measurements",
    "series_measurements",
    "instrument_ledger",
    "mixed_long_params",
]
SupportedFitModel = Literal[
    "linear",
    "polynomial_deg2",
    "polynomial_deg3",
    "exponential_arrhenius",
    "exponential_decay_growth",
    "power_law",
    "piecewise_spline",
    "damped_sinusoid",
    "asymmetric_peak",
    "multi_peak_spectrum",
    "summary_stats",
]
ExperimentFitModel = Literal[SupportedFitModel, "thin_lens"]
UncertaintyGroupingMode = Literal["per_channel", "per_repeat_group", "per_channel_and_group"]
UaMethod = Literal["regression_slope_and_residual", "repeat_group_sample_sem", "sample_sem"]
PlotStrategy = Literal["single_axes", "multi_subplot_per_channel", "grouped_by_unit"]


class Role(str, Enum):
    """Four-level role hierarchy."""

    L0_HUMAN = "L0_HUMAN"
    L1_ORCHESTRATOR = "L1_ORCHESTRATOR"
    L2_AUDITOR = "L2_AUDITOR"
    L3_RULE = "L3_RULE"
    L3_COMPUTE = "L3_COMPUTE"
    L3_REPORT = "L3_REPORT"


class TaskState(str, Enum):
    """Server-enforced Finite State Machine states."""

    SUBMITTED = "SUBMITTED"
    CLARIFYING = "CLARIFYING"
    READY = "READY"
    RUNNING = "RUNNING"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    IN_REVIEW = "IN_REVIEW"
    REWORK = "REWORK"
    BLOCKED = "BLOCKED"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class SopStep(str, Enum):
    """SOP-01 through SOP-07 audit binding steps."""

    SOP_01_INTAKE = "SOP-01_INTAKE"
    SOP_02_RULE_CHECK = "SOP-02_RULE_CHECK"
    SOP_03_DATA_COMPUTE = "SOP-03_DATA_COMPUTE"
    SOP_04_REPORT_DRAFT = "SOP-04_REPORT_DRAFT"
    SOP_05_AUDIT_VERIFY = "SOP-05_AUDIT_VERIFY"
    SOP_06_APPROVAL_GATE = "SOP-06_APPROVAL_GATE"
    SOP_07_CLOSE = "SOP-07_CLOSE"


class AuditDecision(str, Enum):
    """Auditor verdict."""

    PASS = "PASS"
    REWORK = "REWORK"


class SandboxErrorCode(str, Enum):
    """Standardized Docker sandbox error codes."""

    OK = "OK"
    SANDBOX_UNAVAILABLE = "SANDBOX_UNAVAILABLE"
    SANDBOX_TIMEOUT = "SANDBOX_TIMEOUT"
    SANDBOX_OOM = "SANDBOX_OOM"
    SANDBOX_RUNTIME_ERROR = "SANDBOX_RUNTIME_ERROR"
    SANDBOX_POLICY_VIOLATION = "SANDBOX_POLICY_VIOLATION"


# ---------------------------------------------------------------------------
# Domain Exceptions (fail-closed, explicit)
# ---------------------------------------------------------------------------


class SciGuardError(Exception):
    """Base exception for SciGuard."""


LabGuardError = SciGuardError


class SecurityViolationError(SciGuardError):
    """Raised on path traversal, RBAC violation, SQL injection, or policy breach."""


class LeaseInvalidError(SciGuardError):
    """Raised when a lease is missing, expired, revoked, or from a stale generation."""


class BudgetExceededError(SciGuardError):
    """Raised when a task hits 100% of any configured hard budget limit."""


class ApprovalInvalidError(SciGuardError):
    """Raised when an ApprovalToken is missing, tampered, expired, or replayed."""


class SandboxUnavailableError(SciGuardError):
    """Raised when Docker daemon or sandbox image is unavailable (never silently downgraded)."""


class InvalidStateTransitionError(SciGuardError):
    """Raised on illegal FSM transitions or invalid DAG."""


class FormatValidationError(SciGuardError):
    """Raised when controlled format mapping validation fails or is bypassed."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.details = dict(details or {})


# ---------------------------------------------------------------------------
# Core Contracts (Pydantic v2)
# ---------------------------------------------------------------------------


class TabularFormatProfile(BaseModel):
    """Observed source dialect and units for a tabular dataset."""

    model_config = ConfigDict(extra="forbid")

    delimiter: Literal[",", ";", "\t", " ", "|"]
    decimal_mark: Literal[".", ","]
    encoding: str
    has_unit_row: bool
    column_units: dict[str, str]
    empty_columns: list[str]


class StaticPhysicalParameter(BaseModel):
    """Scalar supplied and confirmed by the human submitting the task."""

    model_config = ConfigDict(extra="forbid")

    value: float = Field(allow_inf_nan=False)
    unit: str = Field(min_length=1, max_length=64)
    u_b: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("unit")
    @classmethod
    def validate_unit(cls, value: str) -> str:
        from ..metrology.metrology import normalize_unit_to_si

        unit = value.strip()
        if not unit or unit.lower() == "unit":
            raise ValueError("An explicit physical unit is required")
        try:
            normalize_unit_to_si(unit)
        except ArithmeticError as exc:
            raise ValueError("Unit scale is out of range") from exc
        return unit


def _validate_static_parameters(params: dict[str, StaticPhysicalParameter]) -> dict[str, StaticPhysicalParameter]:
    length = params.get("L")
    if length is not None:
        from ..metrology.metrology import convert_unit_scale

        if length.value <= 0:
            raise ValueError("Pendulum length L must be positive")
        length_m, factor, _ = convert_unit_scale(length.value, length.unit, "m")
        if not 0 < length_m < float("inf") or (length.u_b is not None and length.u_b * factor == float("inf")):
            raise ValueError("Pendulum length or uncertainty is out of range in meters")
    return params


StaticParameters = Annotated[
    dict[Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")], StaticPhysicalParameter],
    AfterValidator(_validate_static_parameters),
]


def validate_experiment_semantics(name: str | None, context: str | None) -> dict[str, str]:
    """Validate advisory text without converting any of it into computational inputs."""
    if name is None and context is None:
        return {}
    from ..tools.rule_tools import find_injection_indicators
    from .secrets import contains_secret

    fields = {}
    for field, value in (("experiment_name", name), ("experiment_context", context)):
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise SecurityViolationError(f"{field} must contain 1 to 500 characters")
        if any(unicodedata.category(c) in {"Cc", "Cf"} and c not in "\n\r\t" for c in value):
            raise SecurityViolationError(f"{field} contains unsupported control characters")
        fields[field] = value.strip()
    text = unicodedata.normalize("NFKC", "\n".join(fields.values()))
    if find_injection_indicators(text):
        raise SecurityViolationError("Experiment name or context contains prompt-injection indicators")
    if contains_secret(text):
        raise SecurityViolationError("Experiment name or context contains a credential-shaped value")
    return fields


class TaskRequest(BaseModel):
    """Incoming task request submitted by L0 Human via CLI/API."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: f"task-{uuid4().hex[:10]}")
    title: str
    experiment_type: str = Field(..., description="e.g. pendulum_g or metal_resistance")
    dataset_path: str
    experiment_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    require_external_publish: bool = False
    requested_by: str = "L0-HUMAN"
    instrument_metadata_policy: InstrumentMetadataPolicy = "strict_ledger"
    dynamic_spec: dict[str, Any] | None = None
    manifest_path: str | None = None
    include_security_rule_fixtures: bool | None = None
    dataset_bundle_paths: list[str] = Field(default_factory=list)
    dataset_bundle: ExperimentDatasetBundle | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    static_params: StaticParameters = Field(default_factory=dict)
    experiment_name: str | None = None
    experiment_context: str | None = None

    @model_validator(mode="after")
    def _check_experiment_semantics(self) -> Self:
        fields = validate_experiment_semantics(self.experiment_name, self.experiment_context)
        self.experiment_name = fields.get("experiment_name")
        self.experiment_context = fields.get("experiment_context")
        return self


class DAGNode(BaseModel):
    """Acyclic task graph node scheduled by L1 Orchestrator."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    role: Role
    sop_step: SopStep
    depends_on: list[str] = Field(default_factory=list)
    description: str = ""


class BudgetLimits(BaseModel):
    """Hard per-task budget caps enforced by the server-side ledger."""

    model_config = ConfigDict(extra="forbid")

    max_llm_calls: int = Field(default=20, ge=1)
    max_tool_calls: int = Field(default=60, ge=1)
    max_wall_time_sec: float = Field(default=180.0, gt=0.0)
    max_tokens: int = Field(default=120_000, ge=1)
    max_cost_usd: float = Field(default=1.00, gt=0.0)


class BudgetUsage(BaseModel):
    """Mutable budget counter tracked by TaskStateMachine."""

    model_config = ConfigDict(extra="forbid")

    llm_calls: int = 0
    tool_calls: int = 0
    wall_time_sec: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0

    def max_utilization_ratio(self, limits: BudgetLimits) -> float:
        """Return highest utilization ratio across all tracked budget dimensions."""
        ratios = [
            self.llm_calls / limits.max_llm_calls,
            self.tool_calls / limits.max_tool_calls,
            self.wall_time_sec / limits.max_wall_time_sec,
            self.tokens / limits.max_tokens,
            self.cost_usd / limits.max_cost_usd,
        ]
        return max(ratios)


class Lease(BaseModel):
    """Time-bounded, generation-pinned execution lease."""

    model_config = ConfigDict(extra="forbid")

    lease_id: str = Field(default_factory=lambda: f"lease-{uuid4().hex[:12]}")
    task_id: str
    role: Role
    generation: int = Field(..., ge=1)
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime
    revoked: bool = False

    def is_active(self, now: datetime | None = None) -> bool:
        """Check whether lease is unrevoked and unexpired."""
        ref = now or datetime.now(UTC)
        return (not self.revoked) and (ref < self.expires_at)


class TaskContract(BaseModel):
    """Authoritative contract produced by L1 Orchestrator for a task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    trace_id: str = Field(default_factory=lambda: f"trace-{uuid4().hex[:12]}")
    generation: int = Field(default=1, ge=1)
    revision: int = Field(default=1, ge=1)
    dag: list[DAGNode]
    budget_limits: BudgetLimits = Field(default_factory=BudgetLimits)
    max_rework_rounds: int = Field(default=2, ge=0, le=5)
    max_retries: int = Field(default=2, ge=0, le=5)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceRef(BaseModel):
    """Traceable reference to a rule clause, DB row, or data record."""

    model_config = ConfigDict(extra="forbid")

    source_type: str  # "rule_clause" | "dataset_row" | "sqlite_row" | "sandbox_output"
    source_id: str
    summary: str


class HandoffArtifact(BaseModel):
    """Structured artifact handed off between agents with SHA-256 integrity."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str = Field(default_factory=lambda: f"art-{uuid4().hex[:10]}")
    task_id: str
    producer_role: Role
    generation: int = Field(..., ge=1)
    revision: int = Field(..., ge=1)
    artifact_type: str  # e.g. "rule_bundle", "compute_result", "report_draft"
    artifact_path: str
    sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    summary_data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @staticmethod
    def sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def sha256_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReworkOrder(BaseModel):
    """Structured rework directive issued by L2 Auditor on REWORK."""

    model_config = ConfigDict(extra="forbid")

    rework_id: str = Field(default_factory=lambda: f"rw-{uuid4().hex[:8]}")
    task_id: str
    round_number: int = Field(..., ge=1)
    target_roles: list[Role]
    failed_checks: list[str]
    corrective_instructions: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ApprovalToken(BaseModel):
    """HMAC-signed L0 approval token bound to task_id, revision, payload_sha256, and expiry."""

    model_config = ConfigDict(extra="forbid")

    token_id: str = Field(default_factory=lambda: f"appr-{uuid4().hex[:10]}")
    task_id: str
    revision: int = Field(..., ge=1)
    action: str = "external_publish"
    payload_sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")
    approved_by: str = "L0-HUMAN"
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime
    signature: str

    @field_validator("action")
    @classmethod
    def _non_empty_action(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("action must not be empty")
        return value

    @staticmethod
    def compute_payload_sha256(payload: bytes | str | dict[str, Any]) -> str:
        """Compute deterministic SHA-256 over approval payload."""
        if isinstance(payload, bytes):
            raw = payload
        elif isinstance(payload, str):
            raw = payload.encode("utf-8")
        else:
            raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _sign(
        token_id: str,
        task_id: str,
        revision: int,
        action: str,
        payload_sha256: str,
        approved_by: str,
        expires_at_iso: str,
        secret: str,
    ) -> str:
        canonical = "|".join(
            [token_id, task_id, str(revision), action, payload_sha256, approved_by, expires_at_iso]
        )
        return hmac.new(secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()

    @classmethod
    def issue(
        cls,
        task_id: str,
        revision: int,
        payload: bytes | str | dict[str, Any],
        secret: str,
        action: str = "external_publish",
        approved_by: str = "L0-HUMAN",
        ttl_seconds: int = 300,
    ) -> ApprovalToken:
        """Create a signed ApprovalToken bound to the exact payload hash."""
        token_id = f"appr-{uuid4().hex[:10]}"
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=ttl_seconds)
        payload_hash = cls.compute_payload_sha256(payload)
        sig = cls._sign(
            token_id=token_id,
            task_id=task_id,
            revision=revision,
            action=action,
            payload_sha256=payload_hash,
            approved_by=approved_by,
            expires_at_iso=expires_at.isoformat(),
            secret=secret,
        )
        return cls(
            token_id=token_id,
            task_id=task_id,
            revision=revision,
            action=action,
            payload_sha256=payload_hash,
            approved_by=approved_by,
            issued_at=now,
            expires_at=expires_at,
            signature=sig,
        )

    def verify(
        self,
        task_id: str,
        revision: int,
        payload: bytes | str | dict[str, Any],
        secret: str,
        action: str = "external_publish",
        now: datetime | None = None,
    ) -> None:
        """Verify HMAC signature, task binding, revision, payload hash, and expiration."""
        ref_now = now or datetime.now(UTC)
        if self.task_id != task_id:
            raise ApprovalInvalidError(f"ApprovalToken task_id mismatch: {self.task_id} != {task_id}")
        if self.revision != revision:
            raise ApprovalInvalidError(f"ApprovalToken revision mismatch: {self.revision} != {revision}")
        if self.action != action:
            raise ApprovalInvalidError(f"ApprovalToken action mismatch: {self.action} != {action}")
        if ref_now >= self.expires_at:
            raise ApprovalInvalidError(f"ApprovalToken {self.token_id} expired at {self.expires_at.isoformat()}")

        expected_hash = self.compute_payload_sha256(payload)
        if not hmac.compare_digest(self.payload_sha256, expected_hash):
            raise ApprovalInvalidError(
                f"ApprovalToken payload_sha256 mismatch (payload modified): {self.payload_sha256} != {expected_hash}"
            )

        expected_sig = self._sign(
            token_id=self.token_id,
            task_id=self.task_id,
            revision=self.revision,
            action=self.action,
            payload_sha256=self.payload_sha256,
            approved_by=self.approved_by,
            expires_at_iso=self.expires_at.isoformat(),
            secret=secret,
        )
        if not hmac.compare_digest(self.signature, expected_sig):
            raise ApprovalInvalidError("ApprovalToken HMAC signature invalid")


class AuditEvent(BaseModel):
    """SOP-bound structured audit event written as one JSONL line."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    trace_id: str
    task_id: str
    sop_step: SopStep
    role: Role
    generation: int = Field(..., ge=1)
    state_from: TaskState
    state_to: TaskState
    event_type: str
    budget_used: BudgetUsage
    payload: dict[str, Any] = Field(default_factory=dict)


class SandboxResult(BaseModel):
    """Structured execution outcome returned by DockerSandbox."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    exit_code: int
    error_code: SandboxErrorCode
    stdout: str = ""
    stderr: str = ""
    duration_sec: float = 0.0
    container_name: str = ""
    output_files: list[str] = Field(default_factory=list)


class FormatMappingPlan(BaseModel):
    """Explicit schema-mapping plan for controlled dataset format conversion."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    target_schema: str
    detected_encoding: str = "utf-8"
    detected_delimiter: str = ","
    column_mapping: dict[str, str] = Field(default_factory=dict)
    derived_columns: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dropped_columns: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    ambiguous_candidates: dict[str, list[str]] = Field(default_factory=dict)
    missing_metadata_fields: list[str] = Field(default_factory=list)
    instrument_metadata_policy: InstrumentMetadataPolicy = "strict_ledger"
    dynamic_spec: dict[str, Any] | None = None
    normalize_missing_tokens: bool = False
    confidence_notes: str = ""
    notes: str = ""

    def compute_sha256(self) -> str:
        """Compute deterministic SHA-256 over canonical mapping fields."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FormatValidationResult(BaseModel):
    """Result of dual-layer (hard rules + LLM semantic audit) mapping validation."""

    model_config = ConfigDict(extra="forbid")

    plan_sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")
    decision: str = Field(..., pattern=r"^(APPROVED|CLARIFYING|REJECTED)$")
    hard_rule_errors: list[str] = Field(default_factory=list)
    semantic_warnings: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    injection_alerts: list[dict[str, Any]] = Field(default_factory=list)
    llm_audited: bool = False


class FormatExportResult(BaseModel):
    """Deterministic export summary and mapping manifest metadata."""

    model_config = ConfigDict(extra="forbid")

    exported_csv_path: str
    manifest_path: str
    rows_before: int
    rows_after: int
    skipped_row_numbers: list[int] = Field(default_factory=list)
    source_to_target: dict[str, str] = Field(default_factory=dict)
    derived_columns: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dropped_columns: list[str] = Field(default_factory=list)
    instrument_metadata_policy: InstrumentMetadataPolicy = "strict_ledger"
    csv_sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")


class ExperimentDetectionResult(BaseModel):
    """Result of hybrid structural + LLM experiment-type classification."""

    model_config = ConfigDict(extra="forbid")

    predicted_type: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    used_llm: bool = False


class DynamicExperimentSpec(BaseModel):
    """Structured temporary contract for unregistered generic physics experiments."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    x_column: str
    x_unit_literal: str = ""
    y_columns: list[str] = Field(..., min_length=1)
    y_unit_literals: dict[str, str] = Field(default_factory=dict)
    recommended_model: Literal["linear", "polynomial", "exponential", "summary_stats"] = "linear"
    polynomial_degree: int = Field(default=2, ge=2, le=4)
    sig_figs_rule: str = "v3_round_up_1_or_2"
    redline_notes: str = (
        "Format stage preserves raw units without scaling, "
        "never backfills fake instrument IDs, and never silently deletes outliers."
    )


class HysteresisPairSpec(BaseModel):
    """Paired loading/unloading hysteresis measurements constrained to fit via their mean."""

    model_config = ConfigDict(extra="forbid")

    load_col: str
    unload_col: str
    mean_col: str
    mean_source: Literal["existing_verified", "derived_mean"]
    unit_literal: str = ""
    max_backlash: float | None = None
    mean_backlash: float | None = None
    max_mean_discrepancy: float | None = None


class DatasetTableSpec(BaseModel):
    """Metadata and role specification for one table inside an ExperimentDatasetBundle."""

    model_config = ConfigDict(extra="forbid")

    table_id: str
    source_path: str
    staged_filename: str = ""
    role: TableRole
    headers: list[str]
    row_count: int = Field(..., ge=0)
    detected_encoding: str = "utf-8"
    detected_delimiter: str = ","
    inline_ledger_columns: list[str] = Field(default_factory=list)
    hysteresis_pairs: list[HysteresisPairSpec] = Field(default_factory=list)
    section_index: int | None = None
    source_line_start: int | None = None
    source_line_end: int | None = None
    table_sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")


class ExperimentDatasetBundle(BaseModel):
    """Structured multi-table experiment data package with separated roles and external ledger."""

    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    root_dir: str
    tables: list[DatasetTableSpec] = Field(..., min_length=1)
    static_param_names: list[str] = Field(default_factory=list)
    repeat_group_names: list[str] = Field(default_factory=list)
    series_table_ids: list[str] = Field(default_factory=list)
    ledger_source: Literal["none", "dedicated_table", "inline_columns", "both"] = "none"
    bundle_sha256: str = ""

    def compute_sha256(self) -> str:
        """Compute deterministic SHA-256 over canonical bundle content excluding bundle_sha256."""
        raw = self.model_dump(mode="json")
        raw.pop("bundle_sha256", None)
        canonical = json.dumps(raw, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ChannelAnalysisSpec(BaseModel):
    """Per-channel modeling and uncertainty specification produced by ModelingPlannerAgent."""

    model_config = ConfigDict(extra="forbid")

    channel_name: str
    y_unit_literal: str = ""
    valid_n: int = Field(..., ge=0)
    missing_count: int = Field(default=0, ge=0)
    primary_model: ExperimentFitModel
    comparison_model: SupportedFitModel | None = None
    u_a_method: UaMethod
    u_a_group_count: int = Field(..., ge=1)
    rationale: str = ""


class PhysicalConstantSpec(BaseModel):
    """Explicitly disclosed physical constant for indirect SymPy formula evaluation."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    name: str
    value: float
    unit: str
    u_c: float = Field(default=0.0, ge=0.0)
    source: str


class FormulaVariableBinding(BaseModel):
    """Binding between a SymPy formula symbol and an upstream numeric quantity in SI units."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    description: str = ""
    source_kind: Literal[
        "static_param",
        "repeat_group",
        "channel_fit_slope",
        "channel_fit_intercept",
        "channel_summary",
        "constant",
    ]
    source_name: str
    raw_unit: str = ""
    si_target_unit: str
    transform: Literal["identity", "reciprocal"] = "identity"


class IndirectFormulaSpec(BaseModel):
    """Symbolic indirect measurand specification executed via SymPy in compute/auditor."""

    model_config = ConfigDict(extra="forbid")

    formula_id: str
    target_symbol: str
    target_name: str
    target_unit: str = "Pa"
    sympy_expr: str
    variables: list[FormulaVariableBinding] = Field(default_factory=list)
    constants: list[PhysicalConstantSpec] = Field(default_factory=list)
    rationale: str = ""


class AnalysisPlan(BaseModel):
    """Structured multi-channel modeling & uncertainty plan governed by SHA-256."""

    model_config = ConfigDict(extra="forbid")

    experiment_type: str
    x_column: str
    x_unit_literal: str = ""
    uncertainty_grouping: UncertaintyGroupingMode
    expected_u_a_count: int = Field(..., ge=1)
    channel_plans: list[ChannelAnalysisSpec] = Field(..., min_length=1)
    plot_strategy: PlotStrategy
    builtin_fast_path: bool = False
    planner_notes: str = ""
    dataset_bundle: ExperimentDatasetBundle | None = None
    hysteresis_pairs: list[HysteresisPairSpec] = Field(default_factory=list)
    primary_series_table_id: str | None = None
    indirect_formulas: list[IndirectFormulaSpec] = Field(default_factory=list)
    selection_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    template_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    static_params: StaticParameters = Field(default_factory=dict)

    def compute_sha256(self) -> str:
        """Compute deterministic SHA-256 over canonical AnalysisPlan fields."""
        fields = self.model_dump(mode="json")
        if not self.static_params:
            fields.pop("static_params")
        if self.selection_sha256 is None:
            fields.pop("selection_sha256")
        if self.template_sha256 is None:
            fields.pop("template_sha256")
        canonical = json.dumps(fields, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AnalysisPlanValidationResult(BaseModel):
    """Result of deterministic hard-rule validation for AnalysisPlan."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    plan_sha256: str = Field(..., pattern=r"^[a-fA-F0-9]{64}$")
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


TaskRequest.model_rebuild()
