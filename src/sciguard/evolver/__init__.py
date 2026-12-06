"""Online self-evolution loop modules: Proposer, Gatekeeper, and Monitor/Rollback."""

from .gatekeeper import (
    EvalSetMetrics,
    EvalThresholds,
    EvolutionGatekeeper,
    GatekeeperDecision,
    PromotionPolicyConfig,
    freeze_promotion_policy,
)
from .monitor_rollback import (
    EvolutionMonitor,
    MonitorVerdict,
    ObservationSample,
    ObservationThresholds,
    extract_observation_sample_from_task_log,
    replay_task_logs_to_observation_window,
)
from .proposer import EvolutionProposer, EvolutionSecurityError, ProposalManifest, SkillDiff

__all__ = [
    "EvolutionProposer",
    "EvolutionSecurityError",
    "ProposalManifest",
    "SkillDiff",
    "EvolutionGatekeeper",
    "GatekeeperDecision",
    "EvalThresholds",
    "PromotionPolicyConfig",
    "freeze_promotion_policy",
    "EvalSetMetrics",
    "EvolutionMonitor",
    "MonitorVerdict",
    "ObservationSample",
    "ObservationThresholds",
    "extract_observation_sample_from_task_log",
    "replay_task_logs_to_observation_window",
]
