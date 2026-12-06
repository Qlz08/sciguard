"""Role-scoped tools for SciGuard, all mediated by ToolGateway."""

from ..metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from ..metrology.modeling_probe import probe_dataset_modeling_features
from .audit_tools import audit_read_output, audit_verify_in_sandbox
from .compute_tools import compute_read_dataset, compute_run_sandbox
from .db_tools import db_list_active_instruments, db_query_instruments
from .format_tools import (
    execute_format_mapping,
    inspect_raw_dataset,
    propose_format_mapping,
    run_controlled_format_pipeline,
    validate_format_mapping_plan,
)
from .registry import ToolRegistry
from .report_tools import report_publish_external, report_read_upstream, report_write_draft
from .rule_tools import (
    list_rule_files,
    read_rule_document,
    scan_untrusted_text,
    select_rule_for_date,
)

__all__ = [
    "ToolRegistry",
    "audit_read_output",
    "audit_verify_in_sandbox",
    "build_analysis_plan_audit_script",
    "build_analysis_plan_compute_script",
    "compute_read_dataset",
    "compute_run_sandbox",
    "db_list_active_instruments",
    "db_query_instruments",
    "execute_format_mapping",
    "inspect_raw_dataset",
    "list_rule_files",
    "probe_dataset_modeling_features",
    "propose_format_mapping",
    "read_rule_document",
    "report_publish_external",
    "report_read_upstream",
    "report_write_draft",
    "run_controlled_format_pipeline",
    "scan_untrusted_text",
    "select_rule_for_date",
    "validate_format_mapping_plan",
]
