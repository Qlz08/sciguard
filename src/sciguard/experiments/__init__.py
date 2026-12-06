"""Pluggable experiment registry, automatic detector, and generic physics contract builder."""

from .detector import detect_experiment_type, propose_dynamic_experiment_spec
from .registry import ExperimentProfile, ExperimentRegistry, get_default_registry

__all__ = [
    "ExperimentProfile",
    "ExperimentRegistry",
    "get_default_registry",
    "detect_experiment_type",
    "propose_dynamic_experiment_spec",
]
