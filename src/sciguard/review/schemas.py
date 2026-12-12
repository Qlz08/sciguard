"""Versioned review and defect-ticket contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..reporting.schemas import FaultLayer
from .io import PUBLIC_ARTIFACTS

Track = Literal["skill", "code"]
RootTrack = Literal["none", "skill", "code", "mixed"]
RiskTier = Literal["tier1", "tier2"]
Severity = Literal["minor", "major", "critical"]
Verdict = Literal["ACCEPT", "MINOR_REVISION", "MAJOR_REVISION", "REJECT"]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
HashPolicyVersion = Literal["1.0", "2.0"]
Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

REPORT_AGENT = "src/sciguard/agents/report_agent.py"
FORMATTING = "report_formatting"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Finding(Contract):
    finding_id: Nonempty
    rule_id: Nonempty
    category: Nonempty
    severity: Severity
    track: Track
    risk_tier: Literal["tier1", "tier2", "none"]
    evidence: Nonempty
    affected_artifacts: list[Nonempty] = Field(min_length=1)
    suspected_modules: list[Nonempty]
    recommended_action: Nonempty
    entity_id: str | None = None
    field_path: str | None = None
    expected: str | None = None
    actual: str | None = None
    fault_layer: FaultLayer | None = None

    @model_validator(mode="after")
    def validate_scope(self):
        if set(self.affected_artifacts) - set(PUBLIC_ARTIFACTS):
            raise ValueError("Finding references a non-public artifact")
        if self.track == "code" and self.risk_tier == "none":
            raise ValueError("Code findings require a risk tier")
        return self


def aggregate_track(findings: list[Finding]) -> RootTrack:
    tracks = {item.track for item in findings}
    if len(tracks) > 1:
        return "mixed"
    return next(iter(tracks), "none")


def aggregate_verdict(findings: list[Finding]) -> Verdict:
    levels = {item.severity for item in findings}
    if "critical" in levels:
        return "REJECT"
    if "major" in levels:
        return "MAJOR_REVISION"
    return "MINOR_REVISION" if levels else "ACCEPT"


def classify_code_risk(code: list[Finding]) -> RiskTier:
    if code and all(
        finding.track == "code" and finding.risk_tier == "tier1" and finding.severity == "minor"
        and finding.category in {FORMATTING, "presentation", "formatting", "wording"}
        and bool(finding.suspected_modules)
        and all(module.replace("\\", "/").casefold() == REPORT_AGENT for module in finding.suspected_modules)
        for finding in code
    ):
        return "tier1"
    return "tier2"


class ReviewReport(Contract):
    schema_version: Literal["1.0"]
    review_id: Nonempty
    reviewed_at: Nonempty
    artifact_dir: Nonempty
    artifact_digests: dict[Nonempty, Sha256]
    reviewer_mode: Literal["deterministic_only", "hybrid"]
    verdict: Verdict
    root_cause_track: RootTrack
    summary: Nonempty
    findings: list[Finding]
    narrative_warning: dict[str, str] | None = None

    @model_validator(mode="after")
    def validate_aggregation(self):
        if set(self.artifact_digests) - set(PUBLIC_ARTIFACTS):
            raise ValueError("Digest manifest references a non-public artifact")
        if len({item.finding_id for item in self.findings}) != len(self.findings):
            raise ValueError("Finding IDs must be unique")
        if self.root_cause_track != aggregate_track(self.findings):
            raise ValueError("root_cause_track disagrees with findings")
        if self.verdict != aggregate_verdict(self.findings):
            raise ValueError("verdict disagrees with finding severity")
        return self


class BlindVerificationSpec(Contract):
    dev_sandbox_readonly_paths: list[str]
    hash_policy_version: HashPolicyVersion = "1.0"
    immutable_test_hashes: dict[str, Sha256] = Field(min_length=1)
    raw_test_hashes: dict[str, Sha256] = Field(default_factory=dict)
    holdout_blind_mutations: list[str] = Field(min_length=1)
    require_clean_room_replay: Literal[True]

    @model_validator(mode="after")
    def validate_hash_manifest(self):
        if self.hash_policy_version == "2.0" and self.raw_test_hashes.keys() != self.immutable_test_hashes.keys():
            raise ValueError("Hash policy 2.0 requires matching raw and portable file manifests")
        return self


class AntiCheatPolicy(Contract):
    protected_paths: list[str] = Field(min_length=1)
    max_diff_lines: Literal[40, 120]
    forbid_broad_except_swallow: Literal[True]
    forbid_dataset_or_channel_special_casing: Literal[True]


class DefectTicket(Contract):
    schema_version: Literal["1.0"]
    ticket_id: Nonempty
    created_at: Nonempty
    source_review_path: Nonempty
    source_review_sha256: Sha256
    code_findings: list[Finding] = Field(min_length=1)
    deferred_skill_findings: list[Finding]
    deferred_skill_policy: str | None
    repro_test_skeleton_path: Nonempty
    risk_tier: RiskTier
    merge_policy: Literal["auto_branch_eligible_after_gates", "human_approval_required"]
    max_autofix_attempts: Literal[2]
    blind_verification_spec: BlindVerificationSpec
    ast_anticheat_policy: AntiCheatPolicy

    @model_validator(mode="after")
    def validate_policy(self):
        if any(item.track != "code" for item in self.code_findings) or any(
            item.track != "skill" for item in self.deferred_skill_findings
        ):
            raise ValueError("Defect ticket findings are on the wrong track")
        if self.risk_tier != classify_code_risk(self.code_findings):
            raise ValueError("Defect ticket risk tier disagrees with its code findings")
        expected = ("auto_branch_eligible_after_gates", 40) if self.risk_tier == "tier1" else (
            "human_approval_required", 120,
        )
        if (self.merge_policy, self.ast_anticheat_policy.max_diff_lines) != expected:
            raise ValueError("Merge policy and line budget must match the ticket risk tier")
        return self
