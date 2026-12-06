"""Scientific metrology core: unit algebra, SI parser, Decimal rounding, modeling probe, and bundle runtime."""

from .analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from .bundle_tools import (
    VALID_MISSING_PLACEHOLDERS,
    classify_table_role,
    detect_hysteresis_pairs,
    inspect_dataset_bundle,
    is_multi_section_file,
    split_multi_section_tabular_text,
    stage_dataset_bundle_inputs,
    validate_no_heterogeneous_concat,
    validate_numeric_column_values,
)
from .metrology import (
    canonicalize_unit_symbol,
    compute_ols_slope_u_b,
    compute_type_b_uncertainty,
    convert_unit_scale,
    derive_parameter_unit,
    format_scientific_with_uncertainty,
    format_value_with_uncertainty,
    normalize_unit_to_si,
    verify_report_v3_consistency,
)
from .modeling_probe import probe_dataset_modeling_features

__all__ = [
    "VALID_MISSING_PLACEHOLDERS",
    "build_analysis_plan_audit_script",
    "build_analysis_plan_compute_script",
    "canonicalize_unit_symbol",
    "classify_table_role",
    "compute_ols_slope_u_b",
    "compute_type_b_uncertainty",
    "convert_unit_scale",
    "derive_parameter_unit",
    "detect_hysteresis_pairs",
    "format_scientific_with_uncertainty",
    "format_value_with_uncertainty",
    "inspect_dataset_bundle",
    "is_multi_section_file",
    "normalize_unit_to_si",
    "probe_dataset_modeling_features",
    "split_multi_section_tabular_text",
    "stage_dataset_bundle_inputs",
    "validate_no_heterogeneous_concat",
    "validate_numeric_column_values",
    "verify_report_v3_consistency",
]
