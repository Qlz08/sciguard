"""SciGuard Interactive CLI Workbench (Zero-Intrusion Outer Shell).

Drives SciGuardEngine via its public contracts without modifying src/sciguard/kernel/ core logic.
Supports Rich TUI dashboards with graceful pure-stdlib fallback, smart contract preflight,
guided controlled format conversion wizard, and seamless task handoff.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sciguard.discovery import (
    DiscoveredDatasetManifest,
    DiscoveryPipeline,
    DiscoveryQuery,
    DiscoveryStatus,
    FigshareSource,
    LocalDirectorySource,
    ZenodoSource,
)
from sciguard.discovery.schemas import FIGSHARE_EXTENSIONS
from sciguard.experiments import (
    detect_experiment_type,
    get_default_registry,
    propose_dynamic_experiment_spec,
)
from sciguard.experiments.template_registry import TEMPLATES
from sciguard.kernel.config import (
    BENCHMARKS_DIR,
    DATASETS_DIR,
    LOGS_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    SKILLS_DIR,
    resolve_safe_task_child,
    validate_task_id,
)
from sciguard.kernel.engine import CancelToken, EngineResult, SciGuardEngine
from sciguard.kernel.gateway import ToolGateway
from sciguard.kernel.llm_client import LLMClient
from sciguard.kernel.schemas import (
    ApprovalToken,
    BudgetLimits,
    FormatExportResult,
    FormatMappingPlan,
    Role,
    SciGuardError,
    SecurityViolationError,
    SopStep,
    StaticParameters,
    StaticPhysicalParameter,
    TaskRequest,
    TaskState,
)
from sciguard.kernel.state_machine import TaskStateMachine
from sciguard.metrology.bundle_tools import inspect_dataset_bundle, is_multi_section_file
from sciguard.tools.format_tools import (
    TARGET_SCHEMAS,
    inspect_raw_dataset,
    propose_format_mapping,
    run_controlled_format_pipeline,
)

from .autofix import add_autofix_arguments, run_autofix_cli
from .evolve import add_evolve_arguments, run_evolve
from .review import add_review_arguments, run_review

try:
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table

    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False

SOP_ORDER: tuple[SopStep, ...] = (
    SopStep.SOP_01_INTAKE,
    SopStep.SOP_02_RULE_CHECK,
    SopStep.SOP_03_DATA_COMPUTE,
    SopStep.SOP_04_REPORT_DRAFT,
    SopStep.SOP_05_AUDIT_VERIFY,
    SopStep.SOP_06_APPROVAL_GATE,
    SopStep.SOP_07_CLOSE,
)

PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "menu_key": "1",
        "label": "正常单摆实验（pendulum_g_normal.csv · 5类陷阱全覆盖）",
        "title": "单摆周期法测量当地重力加速度 g",
        "experiment_type": "pendulum_g",
        "dataset": "pendulum_g_normal.csv",
        "experiment_date": "2026-10-15",
        "require_external_publish": False,
        "inject_rework": False,
    },
    "rework": {
        "menu_key": "2",
        "label": "返工自愈演示（pendulum_g_rework_case.csv · 触发 Auditor REWORK 后自愈）",
        "title": "单摆修约边界与审核返工闭环演示",
        "experiment_type": "pendulum_g",
        "dataset": "pendulum_g_rework_case.csv",
        "experiment_date": "2026-11-02",
        "require_external_publish": False,
        "inject_rework": True,
    },
    "metal": {
        "menu_key": "3",
        "label": "金属电阻率温度系数实验（metal_resistance_temp.csv · 扩展拟合）",
        "title": "金属电阻温度系数线性拟合",
        "experiment_type": "metal_resistance",
        "dataset": "metal_resistance_temp.csv",
        "experiment_date": "2026-10-20",
        "require_external_publish": False,
        "inject_rework": False,
    },
    "boundary": {
        "menu_key": "4",
        "label": "边界拦截演练（pendulum_g_boundary_empty.csv · SOP-01 拦截澄清）",
        "title": "空数据表边界拦截演练",
        "experiment_type": "pendulum_g",
        "dataset": "pendulum_g_boundary_empty.csv",
        "experiment_date": "2026-10-18",
        "require_external_publish": False,
        "inject_rework": False,
    },
    "approval": {
        "menu_key": "5",
        "label": "外发审批门禁演示（pendulum_g_normal.csv · 挂起 PENDING_APPROVAL 现场签发 Token）",
        "title": "单摆实验分析与外部发布审批门禁演示",
        "experiment_type": "pendulum_g",
        "dataset": "pendulum_g_normal.csv",
        "experiment_date": "2026-10-15",
        "require_external_publish": True,
        "inject_rework": False,
    },
}


@dataclass
class PreflightResult:
    """Result of lightweight contract preflight before launching main task execution."""

    compliant: bool
    needs_format_conversion: bool
    resolved_path: str
    missing_required: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    preview: dict[str, Any] = field(default_factory=dict)


def normalize_experiment_date(raw_date: str) -> str:
    """Normalize flexible date inputs like `2026-12-1` or `2026/9/5` to strict `YYYY-MM-DD`."""
    cleaned = raw_date.strip()
    m = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", cleaned)
    if not m:
        raise ValueError(f"日期格式无效: '{raw_date}'，请使用 YYYY-MM-DD（如 2026-12-01）。")
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    dt = datetime(year, month, day)  # validates calendar bounds
    return dt.strftime("%Y-%m-%d")


class WorkbenchUI:
    """Presentation adapter supporting Rich TUI with automatic pure-stdlib fallback."""

    def __init__(self, force_plain: bool = False) -> None:
        self.use_rich = _RICH_AVAILABLE and (not force_plain)
        self.console = Console() if self.use_rich else None

    def banner(self) -> None:
        title = "SciGuard 交互式指挥与运维工作台 (v0.1)"
        subtitle = "四级五角色治理 · 契约预检与受控格式转换 · SOP 实时追踪 · L0 现场审批"
        if self.use_rich and self.console:
            self.console.print(Panel.fit(f"[bold cyan]{title}[/]\n[dim]{subtitle}[/]", border_style="cyan"))
        else:
            print("=" * 72)
            print(f"  {title}")
            print(f"  {subtitle}")
            print("=" * 72)

    def info(self, msg: str) -> None:
        if self.use_rich and self.console:
            self.console.print(f"[cyan][INFO][/] {msg}")
        else:
            print(f"[INFO] {msg}")

    def warn(self, msg: str) -> None:
        if self.use_rich and self.console:
            self.console.print(f"[bold yellow][WARN][/] {msg}")
        else:
            print(f"[WARN] {msg}")

    def error(self, msg: str) -> None:
        if self.use_rich and self.console:
            self.console.print(f"[bold red][ERROR][/] {msg}")
        else:
            print(f"[ERROR] {msg}")

    def panel(self, title: str, body: str, style: str = "green") -> None:
        if self.use_rich and self.console:
            self.console.print(Panel(body, title=f"[bold]{title}[/]", border_style=style))
        else:
            print(f"\n--- [{title}] ---")
            print(body)
            print("-" * (len(title) + 10))

    def show_preview_table(self, headers: list[str], rows: list[dict[str, str]]) -> None:
        if self.use_rich and self.console:
            tbl = Table(title="脱敏前 5 行数据样例预览", show_lines=True)
            for h in headers:
                tbl.add_column(h, overflow="fold")
            for r in rows:
                tbl.add_row(*(str(r.get(h, "")) for h in headers))
            self.console.print(tbl)
        else:
            print("\n--- [脱敏前 5 行数据样例预览] ---")
            print(" | ".join(headers))
            print("-" * 60)
            for r in rows:
                print(" | ".join(str(r.get(h, "")) for h in headers))
            print("-" * 60)

    def show_markdown(self, title: str, md_text: str) -> None:
        if self.use_rich and self.console:
            self.console.print(Panel(Markdown(md_text), title=f"[bold]{title}[/]", border_style="blue"))
        else:
            self.panel(title, md_text)


class LiveSopTracker:
    """Tails logs/task_<id>.jsonl incrementally to render SOP progress, role, generation, and budget."""

    def __init__(self, task_id: str, limits: BudgetLimits) -> None:
        self.task_id = task_id
        self.limits = limits
        self.log_path = LOGS_DIR / f"task_{task_id}.jsonl"
        self.offset = 0
        self.current_step: str = SopStep.SOP_01_INTAKE.value
        self.active_role: str = "L0_HUMAN"
        self.state: str = TaskState.SUBMITTED.value
        self.generation: int = 1
        self.revision: int = 1
        self.budget_used: dict[str, Any] = {
            "llm_calls": 0,
            "tool_calls": 0,
            "wall_time_sec": 0.0,
            "tokens": 0,
            "cost_usd": 0.0,
        }
        self.step_status: dict[str, str] = {s.value: "PENDING" for s in SOP_ORDER}
        self.step_status[SopStep.SOP_01_INTAKE.value] = "ACTIVE"
        self.events: list[dict[str, Any]] = []

    def poll(self) -> list[dict[str, Any]]:
        """Read newly appended JSONL lines and update state snapshot."""
        if not self.log_path.exists():
            return []
        new_events: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            fh.seek(self.offset)
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    ev = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                new_events.append(ev)
                self._apply_event(ev)
            self.offset = fh.tell()
        return new_events

    def _apply_event(self, ev: dict[str, Any]) -> None:
        step = str(ev.get("sop_step", self.current_step))
        etype = str(ev.get("event_type", ""))
        self.active_role = str(ev.get("role", self.active_role))
        self.state = str(ev.get("state_to", self.state))
        self.generation = int(ev.get("generation", self.generation))
        if isinstance(ev.get("budget_used"), dict):
            self.budget_used = ev["budget_used"]
        payload = ev.get("payload") or {}
        if "revision" in payload:
            self.revision = int(payload["revision"])
        elif "new_revision" in payload:
            self.revision = int(payload["new_revision"])

        if step in self.step_status:
            if step != self.current_step and self.step_status.get(self.current_step) == "ACTIVE":
                self.step_status[self.current_step] = "DONE"
            self.current_step = step
            self.step_status[step] = "ACTIVE"

        if etype == "REWORK_ORDERED":
            self.step_status[SopStep.SOP_05_AUDIT_VERIFY.value] = "REWORK"
            self.step_status[SopStep.SOP_03_DATA_COMPUTE.value] = "PENDING"
            self.step_status[SopStep.SOP_04_REPORT_DRAFT.value] = "PENDING"
        elif etype == "AUDIT_PASSED":
            self.step_status[SopStep.SOP_05_AUDIT_VERIFY.value] = "DONE"
        elif etype == "AWAITING_L0_APPROVAL":
            self.step_status[SopStep.SOP_06_APPROVAL_GATE.value] = "WAITING"
        elif etype in {"TASK_COMPLETED", "EXTERNAL_PUBLISH_APPROVED_AND_CLOSED"}:
            for s in SOP_ORDER:
                if self.step_status[s.value] in {"ACTIVE", "WAITING"}:
                    self.step_status[s.value] = "DONE"
            self.step_status[SopStep.SOP_07_CLOSE.value] = "DONE"
        elif etype in {"INTAKE_INTERCEPTED"}:
            self.step_status[SopStep.SOP_01_INTAKE.value] = "CLARIFYING"
        elif etype in {"BUDGET_CIRCUIT_BREAKER", "HUMAN_TAKEOVER_REQUIRED"}:
            self.step_status[step] = "BLOCKED"
        elif etype == "TASK_CANCELLED":
            self.step_status[SopStep.SOP_07_CLOSE.value] = "CANCELLED"

        self.events.append(ev)

    def max_budget_pct(self) -> float:
        ratios = [
            self.budget_used.get("llm_calls", 0) / self.limits.max_llm_calls,
            self.budget_used.get("tool_calls", 0) / self.limits.max_tool_calls,
            self.budget_used.get("wall_time_sec", 0.0) / self.limits.max_wall_time_sec,
            self.budget_used.get("tokens", 0) / self.limits.max_tokens,
            self.budget_used.get("cost_usd", 0.0) / self.limits.max_cost_usd,
        ]
        return round(min(100.0, max(ratios) * 100.0), 1)

    def render_rich(self) -> Any:
        """Build Rich renderable layout for the Live SOP Dashboard."""
        header_tbl = Table.grid(expand=True)
        header_tbl.add_column(ratio=1)
        header_tbl.add_column(ratio=1)
        header_tbl.add_column(ratio=1)
        state_style = "bold green" if self.state == "COMPLETED" else (
            "bold red" if self.state in {"BLOCKED", "FAILED", "CANCELLED"} else "bold yellow"
        )
        header_tbl.add_row(
            f"[bold]Task:[/] [cyan]{self.task_id}[/]",
            f"[bold]State:[/] [{state_style}]{self.state}[/]",
            f"[bold]Role:[/] [magenta]{self.active_role}[/] | [bold]Gen/Rev:[/] {self.generation}/{self.revision}",
        )
        pct = self.max_budget_pct()
        bar_color = "red" if pct >= 80.0 else ("yellow" if pct >= 50.0 else "green")
        header_tbl.add_row(
            f"[bold]LLM Calls:[/] {self.budget_used.get('llm_calls', 0)}/{self.limits.max_llm_calls}",
            f"[bold]Tool Calls:[/] {self.budget_used.get('tool_calls', 0)}/{self.limits.max_tool_calls}",
            f"[bold]Budget Peak:[/] [{bar_color}]{pct:.1f}%[/] | Tokens: {self.budget_used.get('tokens', 0)} | ${self.budget_used.get('cost_usd', 0.0):.5f}",
        )

        sop_tbl = Table(title="SOP-01 ~ SOP-07 实时状态追踪", expand=True)
        sop_tbl.add_column("SOP 阶段", style="bold")
        sop_tbl.add_column("状态", width=14)
        for s in SOP_ORDER:
            st = self.step_status[s.value]
            badge = {
                "DONE": "[bold green]DONE[/]",
                "ACTIVE": "[bold cyan]RUNNING[/]",
                "REWORK": "[bold black on yellow]REWORK ![/]",
                "WAITING": "[bold yellow]WAIT_L0[/]",
                "CLARIFYING": "[bold yellow]CLARIFYING[/]",
                "BLOCKED": "[bold white on red]BLOCKED ![/]",
                "CANCELLED": "[bold red]CANCELLED[/]",
            }.get(st, "[dim]PENDING[/]")
            sop_tbl.add_row(s.value, badge)

        ev_lines: list[str] = []
        for ev in self.events[-8:]:
            et = ev.get("event_type", "")
            line = f"[{ev.get('sop_step')}] {ev.get('role')} -> {et} ({ev.get('state_from')}->{ev.get('state_to')})"
            if et == "REWORK_ORDERED":
                ev_lines.append(f"[bold black on yellow]⚠ {line}[/]")
            elif et in {"BUDGET_CIRCUIT_BREAKER", "HUMAN_TAKEOVER_REQUIRED", "LLM_CALL_FAILED"}:
                ev_lines.append(f"[bold red]✖ {line}[/]")
            elif et in {"AUDIT_PASSED", "TASK_COMPLETED"}:
                ev_lines.append(f"[bold green]✔ {line}[/]")
            else:
                ev_lines.append(f"[dim]• {line}[/]")
        ev_text = "\n".join(ev_lines) if ev_lines else "[dim]等待内核启动...[/]"

        layout = Layout()
        layout.split_column(
            Layout(Panel(header_tbl, title="任务治理与预算账本", border_style="cyan"), size=5),
            Layout(sop_tbl, size=12),
            Layout(Panel(ev_text, title="实时事件流 (最新 8 条)", border_style="blue"), size=11),
        )
        return layout


def run_task_with_live_tracker(
    ui: WorkbenchUI,
    engine: SciGuardEngine,
    request: TaskRequest,
    inject_rework: bool = False,
    budget_limits: BudgetLimits | None = None,
) -> EngineResult:
    """Execute SciGuardEngine.run_task in a worker thread with live SOP tracking and Ctrl+C cancel."""
    limits = budget_limits or BudgetLimits()
    tracker = LiveSopTracker(task_id=request.task_id, limits=limits)
    cancel_token = CancelToken()

    def _rework_demo_hook(_sm: TaskStateMachine, out_dir: Path, revision: int) -> None:
        if inject_rework and revision == 1:
            p = out_dir / "compute_result.json"
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                data["u_c_sig_figs"] = 2
                data["u_c_rounded"] = 0.068
                p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    result_box: dict[str, Any] = {}
    error_box: dict[str, BaseException] = {}

    def _worker() -> None:
        try:
            result_box["result"] = engine.run_task(
                request=request,
                budget_limits=limits,
                cancel_token=cancel_token,
                post_compute_hook=_rework_demo_hook if inject_rework else None,
            )
        except BaseException as exc:  # noqa: BLE001 - relay worker failures to the main thread
            error_box["exc"] = exc

    prev_handler = signal.getsignal(signal.SIGINT)

    def _sigint_handler(_sig: int, _frame: Any) -> None:
        cancel_token.cancel("L0 operator triggered Ctrl+C")
        ui.warn("收到 Ctrl+C 中断信号，正在通知内核回收租约、递增代次并清理沙箱...")

    signal.signal(signal.SIGINT, _sigint_handler)
    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    try:
        if ui.use_rich and ui.console and sys.stdout.isatty():
            with Live(tracker.render_rich(), console=ui.console, refresh_per_second=4) as live:
                while thread.is_alive():
                    tracker.poll()
                    live.update(tracker.render_rich())
                    time.sleep(0.25)
                tracker.poll()
                live.update(tracker.render_rich())
        else:
            ui.info(f"启动任务 {request.task_id}（Ctrl+C 可主动取消并清理沙箱）")
            while thread.is_alive():
                for ev in tracker.poll():
                    _print_plain_event(ev, tracker.max_budget_pct())
                time.sleep(0.25)
            for ev in tracker.poll():
                _print_plain_event(ev, tracker.max_budget_pct())
    finally:
        thread.join(timeout=5.0)
        signal.signal(signal.SIGINT, prev_handler)

    if "exc" in error_box:
        raise error_box["exc"]
    return result_box["result"]


def _print_plain_event(ev: dict[str, Any], budget_pct: float) -> None:
    et = ev.get("event_type", "")
    prefix = "[! REWORK !]" if et == "REWORK_ORDERED" else "[EVENT]"
    print(
        f"{prefix} step={ev.get('sop_step')} role={ev.get('role')} "
        f"gen={ev.get('generation')} {ev.get('state_from')}->{ev.get('state_to')} "
        f"type={et} budget={budget_pct:.1f}%"
    )


def handle_human_in_the_loop(
    ui: WorkbenchUI,
    engine: SciGuardEngine,
    res: EngineResult,
    auto_approve: bool = False,
    input_fn: Callable[[str], str] = input,
) -> EngineResult:
    """Render structured L0 intervention panels for PENDING_APPROVAL, CLARIFYING, BLOCKED, or COMPLETED."""
    if res.final_state == TaskState.PENDING_APPROVAL:
        payload_text = res.pending_publish_payload or ""
        payload_hash = ApprovalToken.compute_payload_sha256(payload_text)
        preview = "\n".join(payload_text.splitlines()[:18])
        ui.panel(
            "L0 审批门禁挂起 (PENDING_APPROVAL)",
            f"Task ID        : {res.task_id}\n"
            f"Revision       : {res.revision}\n"
            f"Payload SHA256 : {payload_hash}\n"
            f"Audit Log      : {res.audit_log_path}\n\n"
            f"--- 待外发报告摘要 (前 18 行) ---\n{preview}",
            style="yellow",
        )
        if auto_approve:
            choice = "y"
            ui.info("--auto-approve 已启用：自动代表 L0 签发 ApprovalToken。")
        else:
            choice = input_fn("是否批准外发并由 L0 现场签发 ApprovalToken？[y/N]: ").strip().lower()

        if choice in {"y", "yes"}:
            if getattr(engine.settings, "approval_secret_is_ephemeral", False):
                ui.info("提示: 当前未设置持久化 SCIGUARD_APPROVAL_SECRET，本会话使用进程级 CSPRNG 临时签名密钥（建议生产环境配置环境变量）。")
            token = ApprovalToken.issue(
                task_id=res.task_id,
                revision=res.revision,
                payload=payload_text,
                secret=engine.settings.approval_secret,
                action="external_publish",
                approved_by="L0-CLI-COMMANDER",
            )
            res = engine.resume_with_approval(res, approval_token=token)
            ui.panel(
                "审批已核销 · 任务闭环完成 (COMPLETED)",
                f"Token ID       : {token.token_id}\n"
                f"Payload SHA256 : {token.payload_sha256}\n"
                f"Final State    : {res.final_state.value}",
                style="green",
            )
        else:
            ui.warn("L0 拒绝外发，任务保留在 PENDING_APPROVAL 状态。")
        return res

    if res.final_state == TaskState.CLARIFYING:
        questions = "\n".join(f"  {i}. {q}" for i, q in enumerate(res.clarification_questions, 1))
        ui.panel(
            "SOP-01 边界拦截 · 等待澄清 (CLARIFYING)",
            f"Task ID    : {res.task_id}\n"
            f"Audit Log  : {res.audit_log_path}\n"
            f"澄清问题清单：\n{questions or '  (请核对输入 CSV 列与日期)'}",
            style="yellow",
        )
        return res

    if res.final_state == TaskState.BLOCKED:
        ticket = json.dumps(res.human_takeover_ticket or {}, ensure_ascii=False, indent=2)
        ui.panel(
            "安全/上限熔断 · 人工接管事件单 (BLOCKED)",
            f"Task ID    : {res.task_id}\n"
            f"Audit Log  : {res.audit_log_path}\n"
            f"接管事件单 :\n{ticket}",
            style="red",
        )
        return res

    if res.final_state == TaskState.CANCELLED:
        ui.panel(
            "任务已主动取消并清理沙箱 (CANCELLED)",
            f"Task ID    : {res.task_id}\n"
            f"Generation : {res.generation}（旧代次租约已全部吊销）\n"
            f"Audit Log  : {res.audit_log_path}",
            style="red",
        )
        return res

    out_dir = Path(res.output_dir)
    cr_path = out_dir / "compute_result.json"
    summary_lines = [
        f"Task ID      : {res.task_id}",
        f"Final State  : {res.final_state.value}",
        f"Gen / Rev    : {res.generation} / {res.revision} (Rework rounds={res.rework_rounds})",
        (f"Budget Used  : LLM={res.budget_used.llm_calls}, Tools={res.budget_used.tool_calls}, "
        f"Tokens={res.budget_used.tokens}, Cost=${res.budget_used.cost_usd:.5f}"),
        f"Output Dir   : {out_dir}",
        f"Audit Log    : {res.audit_log_path}",
    ]
    if cr_path.exists():
        cr = json.loads(cr_path.read_text(encoding="utf-8"))
        summary_lines.extend(
            [
                f"Active Rule  : v{cr.get('active_rule_version')}",
                (f"Result       : {cr.get('primary_value_rounded')} +/- {cr.get('u_c_rounded')} "
                f"(raw={cr.get('primary_value_raw')}, sig_figs={cr.get('u_c_sig_figs')})"),
                f"Outliers     : {cr.get('grubbs_outliers')}",
                f"Missing Meta : {cr.get('missing_metadata_records')}",
            ]
        )
    ui.panel("任务执行完成 (COMPLETED)", "\n".join(summary_lines), style="green")
    return res


# ---------------------------------------------------------------------------
# Smart Preflight & Interactive Controlled Format Conversion Wizard
# ---------------------------------------------------------------------------


def _clean_user_path_input(raw_path: str | Path) -> str:
    """Strip surrounding whitespace and matching outer single/double quotes from CLI path input."""
    s = str(raw_path or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"} and s[0] not in s[1:-1]:
        s = s[1:-1].strip()
    return s


def _resolve_candidate_input(raw_path: str | Path) -> str:
    cleaned = _clean_user_path_input(raw_path)
    p = Path(cleaned)
    if p.is_absolute():
        return str(p)
    # Only resolve bare/relative filenames inside DATASETS_DIR when no parent traversal is present
    if cleaned and ".." not in p.parts and (DATASETS_DIR / p).exists():
        return str(DATASETS_DIR / p)
    return cleaned


def preflight_custom_dataset(
    gateway: ToolGateway,
    dataset_path: str | Path,
    experiment_type: str,
    experiment_date: str,
    dynamic_spec: dict[str, Any] | None = None,
) -> PreflightResult:
    """Inspect raw file via ToolGateway and check compliance against target schema contract."""
    registry = get_default_registry()
    if not registry.has(experiment_type):
        raise ValueError(f"不支持的实验类型 '{experiment_type}'，可选: {registry.list_types()}")
    profile = registry.get(experiment_type)

    candidate = _resolve_candidate_input(dataset_path)
    preview = inspect_raw_dataset(
        gateway=gateway,
        source_path=candidate,
        role=Role.L1_ORCHESTRATOR,
        max_preview_rows=5,
    )
    resolved_path = preview["source_path"]
    headers = list(preview["headers"])
    req_cols = set(profile.required_columns)
    allowed_cols = set(profile.all_known_columns)

    missing_required = sorted(req_cols - set(headers))
    if profile.allows_dynamic_columns:
        extra_columns = []
    else:
        extra_columns = [h for h in headers if h not in allowed_cols]
    issues: list[str] = []

    is_standard_csv = Path(resolved_path).suffix.lower() == ".csv" and preview["detected_delimiter"] == ","
    if not is_standard_csv:
        issues.append(
            f"非标准逗号 CSV（当前后缀='{Path(resolved_path).suffix}', 探测分隔符={preview['detected_delimiter']!r}）。"
        )
    if missing_required:
        issues.append(f"缺少目标实验 '{experiment_type}' 必需标准列: {missing_required}")

    has_unnormalized_missing = False
    if profile.normalize_missing_tokens and preview["preview_rows"]:
        for row in preview["preview_rows"]:
            if any(str(v).strip() in {"未记录", "缺失", "N/A", "NA", "--"} for v in row.values()):
                has_unnormalized_missing = True
                break
        if has_unnormalized_missing:
            issues.append("检测到非数值缺失占位符（如 '未记录' / 'N/A'），需受控规范化为空值并写入 manifest。")

    if experiment_type == "multi_sensor_thermometry":
        sensor_cols = [h for h in headers if h not in allowed_cols]
        if len(sensor_cols) < 2:
            issues.append(f"multi_sensor_thermometry 至少需要 2 个传感器通道列，当前识别到 {sensor_cols}。")
    elif experiment_type == "generic_physics" and dynamic_spec:
        x_col = str(dynamic_spec.get("x_column") or "")
        y_cols = [str(y) for y in (dynamic_spec.get("y_columns") or [])]
        miss_dyn = [c for c in [x_col, *y_cols] if c and c not in headers]
        if miss_dyn:
            issues.append(f"当前 CSV 缺少通用契约声明列: {miss_dyn}")

    if int(preview["total_rows"]) < 3:
        issues.append(f"有效数据行数为 {preview['total_rows']}（Grubbs 与拟合至少需要 3 行）。")

    if "experiment_date" in headers and preview["preview_rows"]:
        preview_dates = sorted(
            {str(r.get("experiment_date", "")).strip() for r in preview["preview_rows"] if str(r.get("experiment_date", "")).strip()}
        )
        if preview_dates and experiment_date not in preview_dates:
            issues.append(f"任务日期 ({experiment_date}) 与样例数据内日期 ({preview_dates}) 不一致。")

    needs_format_conversion = (not is_standard_csv) or bool(missing_required) or has_unnormalized_missing
    compliant = len(issues) == 0
    return PreflightResult(
        compliant=compliant,
        needs_format_conversion=needs_format_conversion,
        resolved_path=resolved_path,
        missing_required=missing_required,
        extra_columns=extra_columns,
        issues=issues,
        preview=preview,
    )


def _select_source_column(raw_choice: str, headers: list[str]) -> str | None:
    token = raw_choice.strip()
    if not token:
        return None
    if token.isdigit():
        idx = int(token) - 1
        if 0 <= idx < len(headers):
            return headers[idx]
    if token in headers:
        return token
    return token


def _render_raw_preview_header(
    ui: WorkbenchUI,
    source_path: str,
    experiment_type: str,
    preview: dict[str, Any],
) -> None:
    headers = list(preview.get("headers") or [])
    sanitized_headers = list(preview.get("sanitized_headers") or headers)
    schema_spec = TARGET_SCHEMAS[experiment_type]
    req_cols = sorted(schema_spec["required"])
    opt_cols = sorted(schema_spec["optional"])
    numbered_headers = ", ".join(f"[{i}] {h}" for i, h in enumerate(sanitized_headers, 1))
    ui.panel(
        "受控格式转换向导 · 原始数据脱敏诊断",
        f"源文件       : {source_path}\n"
        f"目标 Schema  : {experiment_type}\n"
        f"编码/分隔符  : {preview.get('detected_encoding')} / {preview.get('detected_delimiter')!r}\n"
        f"总数据行数   : {preview.get('total_rows')}\n"
        f"源列名清单   : {numbered_headers}\n"
        f"必需标准列   : {req_cols}\n"
        f"可选标准列   : {opt_cols}\n\n"
        "【科学红线声明】转换层仅做结构对齐与受控元信息派生，缺失值保留为空（\"\"）；\n"
        "严禁在此阶段自动换算单位（cm->m / °C->K）、补填缺失 device_id 或剔除异常点。",
        style="cyan",
    )
    ui.show_preview_table(sanitized_headers, preview.get("preview_rows") or [])
    if preview.get("injection_alerts"):
        ui.warn(
            f"检测到 {len(preview['injection_alerts'])} 处疑似提示词注入文本，已在预览中隔离脱敏："
            f"{json.dumps(preview['injection_alerts'], ensure_ascii=False)}"
        )


def _execute_and_render_format_pipeline(
    ui: WorkbenchUI,
    gateway: ToolGateway,
    plan: FormatMappingPlan,
    llm_client: LLMClient | None = None,
    use_llm_audit: bool = True,
    output_base_dir: Path | None = None,
) -> FormatExportResult | None:
    out_dir = (output_base_dir or (OUTPUTS_DIR / "formatted")) / f"fmt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_llm = llm_client
    if use_llm_audit and effective_llm is None:
        effective_llm = LLMClient()

    ui.info("正在执行双重校验（程序硬规则 + LLM 语义审核）并导出...")
    validation, export_res = run_controlled_format_pipeline(
        gateway=gateway,
        plan=plan,
        output_dir=out_dir,
        llm_client=effective_llm,
        use_llm_audit=use_llm_audit,
    )

    if validation.decision != "APPROVED" or export_res is None:
        detail_lines = [
            f"审核结论       : {validation.decision} (转入 CLARIFYING，已阻断导出)",
            f"LLM 语义核查   : {validation.llm_audited}",
        ]
        if validation.hard_rule_errors:
            detail_lines.append("硬规则拦截     :\n  - " + "\n  - ".join(validation.hard_rule_errors))
        if validation.semantic_warnings:
            detail_lines.append("语义风险告警   :\n  - " + "\n  - ".join(validation.semantic_warnings))
        if validation.clarification_questions:
            detail_lines.append("澄清问题清单   :\n  - " + "\n  - ".join(validation.clarification_questions))
        ui.panel("格式映射被拦截 · 拒绝猜测导出 (CLARIFYING)", "\n".join(detail_lines), style="yellow")
        return None

    ui.panel(
        "受控格式转换成功 (APPROVED)",
        f"标准 CSV 路径  : {export_res.exported_csv_path}\n"
        f"映射清单路径   : {export_res.manifest_path}\n"
        f"Plan SHA-256   : {validation.plan_sha256}\n"
        f"CSV SHA-256    : {export_res.csv_sha256}\n"
        f"行数守恒核对   : 转换前 {export_res.rows_before} 行 -> 转换后 {export_res.rows_after} 行 "
        f"(跳过空行: {export_res.skipped_row_numbers})\n"
        f"受控派生列     : {json.dumps(export_res.derived_columns, ensure_ascii=False)}\n"
        f"丢弃冗余列     : {export_res.dropped_columns}",
        style="green",
    )
    return export_res


def run_format_conversion_wizard(
    ui: WorkbenchUI,
    gateway: ToolGateway,
    source_path: str,
    experiment_type: str,
    preview: dict[str, Any],
    llm_client: LLMClient | None = None,
    use_llm_audit: bool = True,
    output_base_dir: Path | None = None,
    input_fn: Callable[[str], str] = input,
) -> FormatExportResult | None:
    """Interactive manual controlled format conversion wizard enforcing scientific & SHA-256 redlines."""
    headers = list(preview.get("headers") or [])
    schema_spec = TARGET_SCHEMAS[experiment_type]
    req_cols = sorted(schema_spec["required"])
    opt_cols = sorted(schema_spec["optional"])

    _render_raw_preview_header(ui, source_path, experiment_type, preview)

    mode = input_fn("请选择映射方式: [1] 逐项引导映射（推荐） / [2] 批量输入 JSON 映射 / [q] 取消: ").strip().lower()
    if mode in {"q", "quit", "exit"}:
        ui.info("已取消格式转换。")
        return None

    column_mapping: dict[str, str] = {}
    ambiguous_fields: list[str] = []

    if mode == "2":
        raw_json = input_fn('请输入 JSON 映射字典（格式 {"源列名": "目标标准列名"}）: ').strip()
        try:
            parsed_map = json.loads(raw_json)
            if not isinstance(parsed_map, dict):
                raise TypeError("映射必须是 JSON 对象")
            column_mapping = {str(k): str(v) for k, v in parsed_map.items()}
        except (ValueError, TypeError) as exc:
            ui.error(f"JSON 映射解析失败: {exc}")
            return None
        amb_raw = input_fn("是否存在歧义/无法确定的源字段？如有请逗号分隔输入，否则直接回车: ").strip()
        if amb_raw:
            ambiguous_fields = [x.strip() for x in amb_raw.split(",") if x.strip()]
    else:
        ui.info("逐项引导映射说明：直接回车采用同名默认项；输入源列名或编号 [1..N]；输入 `?` 标记为歧义字段；输入 `-` 留空不映射。")
        for target_col in req_cols + opt_cols:
            is_req = target_col in schema_spec["required"]
            tag = "必需" if is_req else "可选"
            default_src = target_col if target_col in headers else ""
            prompt_str = (
                f"  [{tag}] 目标列 `{target_col}` <- 源列名/编号"
                + (f" [默认: {default_src}]" if default_src else " [回车跳过/?标歧义]")
                + ": "
            )
            ans = input_fn(prompt_str).strip()
            if not ans:
                if default_src:
                    column_mapping[default_src] = target_col
                continue
            if ans in {"-", "skip", "none"}:
                continue
            if ans == "?":
                ambiguous_fields.append(f"{target_col} (用户标记存在语义歧义，待进一步核实)")
                continue
            chosen_src = _select_source_column(ans, headers)
            if chosen_src:
                if chosen_src in column_mapping:
                    ui.warn(f"源列 '{chosen_src}' 已被映射到 '{column_mapping[chosen_src]}'，请核对。")
                column_mapping[chosen_src] = target_col

        extra_amb = input_fn("是否还有其他无法确定含义的源字段？如有请逗号分隔输入，否则直接回车: ").strip()
        if extra_amb:
            ambiguous_fields.extend(x.strip() for x in extra_amb.split(",") if x.strip())

    dropped_columns = [h for h in headers if h not in column_mapping]
    plan = FormatMappingPlan(
        source_path=source_path,
        target_schema=experiment_type,
        detected_encoding=str(preview.get("detected_encoding", "utf-8")),
        detected_delimiter=str(preview.get("detected_delimiter", ",")),
        column_mapping=column_mapping,
        dropped_columns=dropped_columns,
        ambiguous_fields=ambiguous_fields,
        notes="Generated via CLI Format Conversion Wizard",
    )
    ui.panel(
        "映射草案摘要 (FormatMappingPlan)",
        f"Plan SHA-256 : {plan.compute_sha256()}\n"
        f"映射关系     : {json.dumps(plan.column_mapping, ensure_ascii=False)}\n"
        f"丢弃列       : {plan.dropped_columns}\n"
        f"歧义字段     : {plan.ambiguous_fields}",
        style="blue",
    )
    return _execute_and_render_format_pipeline(
        ui=ui,
        gateway=gateway,
        plan=plan,
        llm_client=llm_client,
        use_llm_audit=use_llm_audit,
        output_base_dir=output_base_dir,
    )


def run_auto_format_conversion(
    ui: WorkbenchUI,
    gateway: ToolGateway,
    source_path: str,
    experiment_type: str,
    experiment_date: str | None,
    preview: dict[str, Any],
    llm_client: LLMClient | None = None,
    use_llm_audit: bool = True,
    auto_format: bool = False,
    dynamic_spec: dict[str, Any] | None = None,
    output_base_dir: Path | None = None,
    input_fn: Callable[[str], str] = input,
) -> FormatExportResult | None:
    """Default LLM-inferred format mapping workflow with single-select ambiguity & metadata policy resolution."""
    _render_raw_preview_header(ui, source_path, experiment_type, preview)

    effective_llm = llm_client or LLMClient()
    ui.info("正在调用 LLM 基于脱敏前 5 行样例自动推断字段映射与受控元信息派生草案...")
    plan = propose_format_mapping(
        gateway=gateway,
        role=Role.L1_ORCHESTRATOR,
        preview=preview,
        target_schema=experiment_type,
        experiment_date=experiment_date,
        llm_client=effective_llm,
        dynamic_spec=dynamic_spec,
    )

    ui.panel(
        "LLM 自动推断映射草案 (FormatMappingPlan)",
        f"Plan SHA-256   : {plan.compute_sha256()}\n"
        f"自动映射列     : {json.dumps(plan.column_mapping, ensure_ascii=False)}\n"
        f"受控派生列     : {json.dumps(plan.derived_columns, ensure_ascii=False)}\n"
        f"缺失仪器元信息 : {plan.missing_metadata_fields}\n"
        f"当前台账策略   : {plan.instrument_metadata_policy}\n"
        f"丢弃冗余列     : {plan.dropped_columns}\n"
        f"待消歧字段     : {plan.ambiguous_fields}\n"
        f"候选列选项     : {json.dumps(plan.ambiguous_candidates, ensure_ascii=False)}\n"
        f"推断置信说明   : {plan.confidence_notes}",
        style="blue",
    )

    # 1) Concise numbered single-select resolution for ambiguous multi-candidate fields
    if plan.ambiguous_candidates and not (auto_format and input_fn is input):
        updated_mapping = dict(plan.column_mapping)
        updated_ambiguous = list(plan.ambiguous_fields)
        updated_candidates = dict(plan.ambiguous_candidates)
        updated_dropped = list(plan.dropped_columns)
        resolved_notes: list[str] = []

        for tgt_col, candidates in plan.ambiguous_candidates.items():
            opt_text = "\n".join(f"  [{idx}] {col}" for idx, col in enumerate(candidates, 1))
            ui.panel(
                f"需要单选消歧：{tgt_col}",
                f"检测到多个候选测量列可映射到 `{tgt_col}`（严禁模型擅自猜测）：\n{opt_text}\n  [0] 均不确认 / 转入 CLARIFYING 人工澄清",
                style="yellow",
            )
            ans = input_fn(f"请选择 `{tgt_col}` 对应的源列编号 [1..{len(candidates)} / 0]: ").strip()
            if ans.isdigit() and 1 <= int(ans) <= len(candidates):
                chosen_col = candidates[int(ans) - 1]
                updated_mapping[chosen_col] = tgt_col
                dropped_cands = []
                for other_col in candidates:
                    if other_col != chosen_col:
                        dropped_cands.append(other_col)
                        if other_col not in updated_dropped:
                            updated_dropped.append(other_col)
                if tgt_col in updated_ambiguous:
                    updated_ambiguous.remove(tgt_col)
                updated_candidates.pop(tgt_col, None)
                resolved_notes.append(
                    f"User explicitly confirmed `{chosen_col}` -> `{tgt_col}` via CLI single-select; "
                    f"other candidates {dropped_cands} intentionally dropped."
                )
                ui.info(f"已确认单选映射: `{chosen_col}` -> `{tgt_col}`")
            else:
                ui.warn(f"未确认 `{tgt_col}`，保留歧义状态并交由审核闸门拦截 (CLARIFYING)。")

        final_conf_notes = (
            " ".join(resolved_notes) if resolved_notes and not updated_ambiguous else plan.confidence_notes
        )
        plan = FormatMappingPlan(
            source_path=plan.source_path,
            target_schema=plan.target_schema,
            detected_encoding=plan.detected_encoding,
            detected_delimiter=plan.detected_delimiter,
            column_mapping=updated_mapping,
            derived_columns=plan.derived_columns,
            dropped_columns=updated_dropped,
            ambiguous_fields=updated_ambiguous,
            ambiguous_candidates=updated_candidates,
            missing_metadata_fields=plan.missing_metadata_fields,
            instrument_metadata_policy=plan.instrument_metadata_policy,
            dynamic_spec=plan.dynamic_spec,
            normalize_missing_tokens=plan.normalize_missing_tokens,
            confidence_notes=final_conf_notes,
            notes=(plan.notes + " + " + " ".join(resolved_notes)) if resolved_notes else plan.notes,
        )

    # 2) Interactive 3-way resolution for missing required instrument metadata (never silently drop downstream!)
    if plan.missing_metadata_fields and not plan.ambiguous_fields:
        updated_derived = dict(plan.derived_columns)
        updated_ambiguous = list(plan.ambiguous_fields)
        updated_missing = list(plan.missing_metadata_fields)
        policy = plan.instrument_metadata_policy
        policy_note = ""

        if auto_format:
            policy = "data_only_no_ledger"
            updated_missing = []
            policy_note = "Auto-format mode declared missing instrument columns as data_only_no_ledger (skipping ledger u_B)."
            ui.warn(
                f"原表缺少台账字段 {plan.missing_metadata_fields}；`--auto-format` 已自动声明为 "
                "`data_only_no_ledger`（保留全部测量点，仅评估 A 类不确定度 u_A，不计入台账 u_B）。"
            )
        else:
            ui.panel(
                "缺失仪器台账元信息 · 请选择治理策略",
                f"目标实验 `{experiment_type}` 缺少标准仪器编号列: {plan.missing_metadata_fields}\n"
                "  [1] 现场补充真实仪器编号（例如 RULE-001 / OHM-001，下游正常查台账算 u_B）\n"
                "  [2] 声明为无仪器台账的纯数据表（保留空值 \"\"，保留全部测量点，仅算 u_A 并在报告显式告警）\n"
                "  [0] 暂不运行（转入 CLARIFYING 阻断导出）",
                style="yellow",
            )
            choice = input_fn("请选择策略 [1 / 2 / 0]: ").strip()
            if choice == "1":
                for fld in plan.missing_metadata_fields:
                    val = input_fn(f"  请输入真实的 `{fld}` 编号（留空则中止）: ").strip()
                    if not val:
                        updated_ambiguous.append(f"missing_metadata:{fld}")
                    else:
                        updated_derived[fld] = {"source": "user_confirmed_constant", "value": val}
                if not updated_ambiguous:
                    policy = "user_supplied"
                    updated_missing = []
                    policy_note = "User supplied verified instrument IDs via CLI prompt (policy=user_supplied)."
            elif choice == "2":
                policy = "data_only_no_ledger"
                updated_missing = []
                policy_note = "User declared data_only_no_ledger: retain all measurement rows, compute u_A only, skip u_B."
                ui.warn("已设置为 `data_only_no_ledger`：严禁伪造编号，下游将保留全部数据点并在报告注明未计入台账 u_B。")
            else:
                for fld in plan.missing_metadata_fields:
                    updated_ambiguous.append(f"missing_metadata:{fld}")
                policy_note = "User deferred missing instrument metadata resolution -> CLARIFYING."
                ui.warn("已选择暂不运行，交由校验闸门拦截并阻断导出 (CLARIFYING)。")

        plan = FormatMappingPlan(
            source_path=plan.source_path,
            target_schema=plan.target_schema,
            detected_encoding=plan.detected_encoding,
            detected_delimiter=plan.detected_delimiter,
            column_mapping=plan.column_mapping,
            derived_columns=updated_derived,
            dropped_columns=plan.dropped_columns,
            ambiguous_fields=updated_ambiguous,
            ambiguous_candidates=plan.ambiguous_candidates,
            missing_metadata_fields=updated_missing,
            instrument_metadata_policy=policy,
            dynamic_spec=plan.dynamic_spec,
            normalize_missing_tokens=plan.normalize_missing_tokens,
            confidence_notes=(plan.confidence_notes + " " + policy_note).strip(),
            notes=(plan.notes + " | " + policy_note).strip(" |"),
        )

    if not plan.ambiguous_fields and not auto_format:
        confirm = input_fn(
            "确认执行自动转换并进入校验？[Enter/Y 自动执行] / [M] 手工微调映射 / [N] 取消: "
        ).strip().lower()
        if confirm in {"n", "no", "q", "quit"}:
            ui.info("已取消自动格式转换。")
            return None
        if confirm in {"m", "manual"}:
            return run_format_conversion_wizard(
                ui=ui,
                gateway=gateway,
                source_path=source_path,
                experiment_type=experiment_type,
                preview=preview,
                llm_client=effective_llm,
                use_llm_audit=use_llm_audit,
                output_base_dir=output_base_dir,
                input_fn=input_fn,
            )

    return _execute_and_render_format_pipeline(
        ui=ui,
        gateway=gateway,
        plan=plan,
        llm_client=effective_llm,
        use_llm_audit=use_llm_audit,
        output_base_dir=output_base_dir,
    )


def _handle_custom_task_flow(
    ui: WorkbenchUI,
    input_fn: Callable[[str], str] = input,
    auto_format: bool = False,
) -> None:
    """Menu [6] workflow: Input -> Auto Experiment Detection -> Smart Preflight -> LLM Auto Format -> Execution."""
    registry = get_default_registry()
    avail = sorted(p.name for p in DATASETS_DIR.glob("*.csv"))
    ui.info(f"可用标准/示例数据集 (benchmarks/sample_datasets/): {', '.join(avail)}")
    raw_input = input_fn("请输入数据文件路径、目录路径或逗号分隔多文件路径（默认 pendulum_g_normal.csv）: ")
    raw_path = _clean_user_path_input(raw_input) or "pendulum_g_normal.csv"

    engine = SciGuardEngine()
    has_multi_sep = ("," in raw_path or ";" in raw_path) and not Path(raw_path).exists()
    if has_multi_sep:
        multi_parts = [
            _resolve_candidate_input(_clean_user_path_input(seg))
            for seg in re.split(r"[,;]", raw_path)
            if _clean_user_path_input(seg)
        ]
        resolved_input_str = ""
        resolved_input_path = Path(multi_parts[0]) if multi_parts else Path(raw_path)
        is_bundle_mode = True
    else:
        multi_parts = []
        resolved_input_str = _resolve_candidate_input(raw_path)
        resolved_input_path = Path(resolved_input_str)
        is_multi_sec = (
            resolved_input_path.exists()
            and resolved_input_path.is_file()
            and is_multi_section_file(resolved_input_path)
        )
        is_bundle_mode = (resolved_input_path.exists() and resolved_input_path.is_dir()) or is_multi_sec

    if is_bundle_mode:
        bundle_src: list[str] | Path = multi_parts if has_multi_sep else resolved_input_path
        bundle = inspect_dataset_bundle(
            gateway=engine.gateway,
            source_inputs=bundle_src,
            role=Role.L1_ORCHESTRATOR,
        )
        tbl_lines = "\n".join(
            f"  - [{t.role}] {t.table_id} ({Path(t.source_path).name}, {t.row_count} 行"
            + (f", 分节 #{t.section_index} L{t.source_line_start}-L{t.source_line_end}" if t.section_index is not None else "")
            + (f", 成对回程={len(t.hysteresis_pairs)}" if t.hysteresis_pairs else "")
            + ")"
            for t in bundle.tables
        )
        ui.panel(
            "多表/分节数据包结构化识别 (ExperimentDatasetBundle)",
            f"Bundle ID     : {bundle.bundle_id}\n"
            f"Bundle SHA256 : {bundle.bundle_sha256[:16]}...\n"
            f"外部台账来源  : {bundle.ledger_source}\n"
            f"静态标量参数  : {bundle.static_param_names}\n"
            f"重复测量组    : {bundle.repeat_group_names}\n"
            f"序列测量表    : {bundle.series_table_ids}\n"
            f"成员表角色清单:\n{tbl_lines}",
            style="cyan",
        )
        series_tables = [t for t in bundle.tables if t.role == "series_measurements"]
        if not series_tables:
            ui.warn("数据包中未发现 series_measurements 序列测量表，无法发起回归分析。")
            return
        primary_series_path = series_tables[0].source_path
        initial_preview = inspect_raw_dataset(
            gateway=engine.gateway,
            source_path=primary_series_path,
            role=Role.L1_ORCHESTRATOR,
            max_preview_rows=5,
        )
        if series_tables[0].section_index is not None:
            merged_headers = list(dict.fromkeys([*(initial_preview.get("raw_headers") or []), *series_tables[0].headers]))
            initial_preview["raw_headers"] = merged_headers
            initial_preview["sanitized_headers"] = merged_headers
        exp_hint = input_fn(
            "请输入实验类型（直接回车启用智能自动识别，或手动输入如 youngs_modulus_optical_lever / mechanics_linear_fit / generic_physics）: "
        ).strip()
        if exp_hint and registry.has(exp_hint):
            exp_type = exp_hint
        else:
            det = detect_experiment_type(
                gateway=engine.gateway,
                preview=initial_preview,
                role=Role.L1_ORCHESTRATOR,
                llm_client=engine.llm,
                use_llm=True,
            )
            exp_type = det.predicted_type
        while True:
            raw_date = input_fn("请输入实验日期 (YYYY-MM-DD) [2026-12-01]: ").strip() or "2026-12-01"
            try:
                exp_date = normalize_experiment_date(raw_date)
                break
            except ValueError as exc:
                ui.warn(str(exc))
        pub = input_fn("是否需要外部发布审批门禁? [y/N]: ").strip().lower() in {"y", "yes"}
        chosen_policy = "external_bundle_ledger" if bundle.ledger_source != "none" else "data_only_no_ledger"
        stamp = datetime.now().strftime("%H%M%S")
        req = TaskRequest(
            task_id=f"cli-bundle-{stamp}",
            title=f"多表数据包实验任务 ({bundle.bundle_id})",
            experiment_type=exp_type,
            dataset_path=primary_series_path,
            dataset_bundle_paths=[t.source_path for t in bundle.tables],
            dataset_bundle=bundle,
            experiment_date=exp_date,
            require_external_publish=pub,
            instrument_metadata_policy=chosen_policy,  # type: ignore[arg-type]
        )
        res = run_task_with_live_tracker(ui, engine, req, inject_rework=False)
        handle_human_in_the_loop(ui, engine, res, auto_approve=False, input_fn=input_fn)
        return

    initial_preview = inspect_raw_dataset(
        gateway=engine.gateway,
        source_path=resolved_input_str,
        role=Role.L1_ORCHESTRATOR,
        max_preview_rows=5,
    )

    exp_hint = input_fn(
        "请输入实验类型（直接回车启用智能自动识别，或手动输入 ID 如 pendulum_g / multi_sensor_thermometry / generic_physics）: "
    ).strip()

    if exp_hint:
        if not registry.has(exp_hint):
            ui.warn(f"未在注册表找到 '{exp_hint}'，自动启用智能分类器识别...")
            exp_hint = ""
        else:
            exp_type = exp_hint

    if not exp_hint:
        ui.info("正在基于脱敏表头与前 5 行样例自动识别实验类型...")
        det = detect_experiment_type(
            gateway=engine.gateway,
            preview=initial_preview,
            role=Role.L1_ORCHESTRATOR,
            llm_client=engine.llm,
            use_llm=True,
        )
        top_cands = det.candidates[:5]
        cand_lines = "\n".join(
            f"  [{i}] {c['experiment_type']} (score={c.get('score')}): {c.get('reason')}"
            for i, c in enumerate(top_cands, 1)
        )
        ui.panel(
            "实验类型智能识别结果",
            f"推荐类型 : {det.predicted_type} (confidence={det.confidence:.2f})\n"
            f"识别依据 : {det.rationale}\n"
            f"候选清单 :\n{cand_lines}",
            style="cyan",
        )
        if auto_format:
            exp_type = det.predicted_type
        elif det.confidence >= 0.75 and det.predicted_type != "generic_physics":
            sel = input_fn(
                f"确认实验类型？[Enter 采用 {det.predicted_type} / 1..{len(top_cands)} 切换候选 / g 切换 generic_physics]: "
            ).strip().lower()
            if sel == "g":
                exp_type = "generic_physics"
            elif sel.isdigit() and 1 <= int(sel) <= len(top_cands):
                exp_type = str(top_cands[int(sel) - 1]["experiment_type"])
            else:
                exp_type = det.predicted_type
        else:
            sel = input_fn(
                f"请单选实验类型 [Enter 默认 {det.predicted_type} / 1..{len(top_cands)}]: "
            ).strip()
            if sel.isdigit() and 1 <= int(sel) <= len(top_cands):
                exp_type = str(top_cands[int(sel) - 1]["experiment_type"])
            else:
                exp_type = det.predicted_type

    while True:
        raw_date = input_fn("请输入实验日期 (YYYY-MM-DD，支持 2026-12-1 自动补零) [2026-10-15]: ").strip() or "2026-10-15"
        try:
            exp_date = normalize_experiment_date(raw_date)
            if exp_date != raw_date:
                ui.info(f"日期已自动规范化为: {exp_date}")
            break
        except ValueError as exc:
            ui.warn(str(exc))

    pub = input_fn("是否需要外部发布审批门禁? [y/N]: ").strip().lower() in {"y", "yes"}

    dynamic_spec_dict: dict[str, Any] | None = None
    if exp_type == "generic_physics":
        ui.info("进入通用物理实验兜底模式，正在生成临时结构化契约 DynamicExperimentSpec...")
        dyn_spec = propose_dynamic_experiment_spec(
            gateway=engine.gateway,
            preview=initial_preview,
            role=Role.L1_ORCHESTRATOR,
            llm_client=engine.llm,
        )
        ui.panel(
            "通用物理实验临时契约 (DynamicExperimentSpec)",
            f"实验名称   : {dyn_spec.experiment_name}\n"
            f"自变量 X   : {dyn_spec.x_column} (原单位: {dyn_spec.x_unit_literal or '无'})\n"
            f"因变量 Y   : {dyn_spec.y_columns} (原单位: {json.dumps(dyn_spec.y_unit_literals, ensure_ascii=False)})\n"
            f"推荐模型   : {dyn_spec.recommended_model}\n"
            f"红线声明   : {dyn_spec.redline_notes}",
            style="magenta",
        )
        if not auto_format:
            ok_dyn = input_fn("确认使用该临时契约执行？[Enter/Y 确认 / n 取消]: ").strip().lower()
            if ok_dyn in {"n", "no", "q", "quit"}:
                ui.info("已取消通用物理实验分析。")
                return
        dynamic_spec_dict = dyn_spec.model_dump(mode="json")

    preflight = preflight_custom_dataset(
        gateway=engine.gateway,
        dataset_path=resolved_input_str,
        experiment_type=exp_type,
        experiment_date=exp_date,
        dynamic_spec=dynamic_spec_dict,
    )

    profile = registry.get(exp_type)
    chosen_policy = profile.default_instrument_policy
    chosen_manifest_path: str | None = None
    target_dataset_path = preflight.resolved_path

    if not preflight.compliant:
        diag_lines = [
            f"文件路径       : {preflight.resolved_path}",
            f"目标实验类型   : {exp_type}",
            f"探测编码/分隔  : {preflight.preview.get('detected_encoding')} / {preflight.preview.get('detected_delimiter')!r}",
            f"缺失必需标准列 : {preflight.missing_required}",
            f"额外未对齐列   : {preflight.extra_columns}",
            "诊断问题列表   :\n  - " + "\n  - ".join(preflight.issues),
        ]
        ui.panel("契约预检发现不合规/差异项", "\n".join(diag_lines), style="yellow")

        if preflight.needs_format_conversion:
            if not auto_format:
                launch = input_fn("是否立即启动【LLM 智能格式对齐与转换】？[Y/n]: ").strip().lower()
                if launch in {"n", "no", "q", "quit"}:
                    ui.info("已取消转换并保留原文件；未发起计算任务。")
                    return
            export_res = run_auto_format_conversion(
                ui=ui,
                gateway=engine.gateway,
                source_path=preflight.resolved_path,
                experiment_type=exp_type,
                experiment_date=exp_date,
                preview=preflight.preview,
                llm_client=engine.llm,
                use_llm_audit=True,
                auto_format=auto_format,
                dynamic_spec=dynamic_spec_dict,
                input_fn=input_fn,
            )
            if export_res is None:
                return
            chosen_policy = export_res.instrument_metadata_policy
            chosen_manifest_path = export_res.manifest_path
            if not auto_format:
                cont = input_fn("标准 CSV 已导出，是否立即衔接 SciGuard 执行分析任务？[Y/n]: ").strip().lower()
                if cont in {"n", "no"}:
                    ui.info(f"已仅完成导出：CSV={export_res.exported_csv_path}，Manifest={export_res.manifest_path}")
                    return
            target_dataset_path = export_res.exported_csv_path
        else:
            cont_anyway = input_fn("当前数据存在边界异常（如行数不足/日期冲突），是否仍交由 SOP-01 内核正式拦截留痕？[y/N]: ").strip().lower()
            if cont_anyway not in {"y", "yes"}:
                return

    stamp = datetime.now().strftime("%H%M%S")
    req = TaskRequest(
        task_id=f"cli-custom-{stamp}",
        title=f"自定义实验任务 ({Path(target_dataset_path).name})",
        experiment_type=exp_type,
        dataset_path=target_dataset_path,
        experiment_date=exp_date,
        require_external_publish=pub,
        instrument_metadata_policy=chosen_policy,
        dynamic_spec=dynamic_spec_dict,
        manifest_path=chosen_manifest_path,
    )
    res = run_task_with_live_tracker(ui, engine, req, inject_rework=False)
    handle_human_in_the_loop(ui, engine, res, auto_approve=False, input_fn=input_fn)


# ---------------------------------------------------------------------------
# Ops & Clean Toolbox
# ---------------------------------------------------------------------------


def ops_show_skill_version(ui: WorkbenchUI) -> None:
    """Display active skill version and registry summary."""
    active_path = SKILLS_DIR / "active_version.json"
    reg_path = SKILLS_DIR / "version_registry.json"
    active_txt = active_path.read_text(encoding="utf-8") if active_path.exists() else "{}"
    lines = [f"skills/active_version.json:\n{active_txt}"]
    if reg_path.exists():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        lines.append(
            f"\nRegistry Summary: active={reg.get('active_version')}, "
            f"stable={reg.get('stable_version')}, "
            f"versions={list((reg.get('versions') or {}).keys())}"
        )
    ui.panel("当前 Skills 激活版本与进化注册表", "\n".join(lines), style="cyan")


def ops_run_sandbox_reset(ui: WorkbenchUI) -> None:
    """Execute scripts/sandbox_reset.ps1 (Windows) or sandbox_reset.sh (POSIX)."""
    if os.name == "nt":
        cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(PROJECT_ROOT / "scripts" / "sandbox_reset.ps1")]
    else:
        cmd = ["bash", str(PROJECT_ROOT / "scripts" / "sandbox_reset.sh")]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    style = "green" if proc.returncode == 0 else "red"
    ui.panel(f"沙箱重置脚本执行结果 (exit={proc.returncode})", output or "(无输出)", style=style)


def ops_show_latest_output(ui: WorkbenchUI) -> None:
    """Inspect the most recently modified task output directory under outputs/."""
    if not OUTPUTS_DIR.exists():
        ui.warn("outputs/ 目录尚不存在。")
        return
    candidates = [
        p for p in OUTPUTS_DIR.iterdir()
        if p.is_dir() and p.name not in {"benchmarks", "evolver", "evidence", "formatted"}
    ]
    if not candidates:
        ui.warn("outputs/ 下暂无任务输出目录。")
        return
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    files = sorted(f.name for f in latest.iterdir() if f.is_file())
    lines = [f"目录: {latest}", f"产物文件: {', '.join(files)}"]
    cr_path = latest / "compute_result.json"
    if cr_path.exists():
        cr = json.loads(cr_path.read_text(encoding="utf-8"))
        lines.append(
            f"核心结果: {cr.get('primary_value_rounded')} +/- {cr.get('u_c_rounded')} "
            f"(rule=v{cr.get('active_rule_version')}, clean_n={cr.get('clean_n')})"
        )
    ui.panel("最近一次任务输出摘要", "\n".join(lines), style="blue")


def _build_preset_request(preset_key: str) -> tuple[TaskRequest, bool]:
    cfg = PRESET_SCENARIOS[preset_key]
    stamp = datetime.now().strftime("%H%M%S")
    req = TaskRequest(
        task_id=f"cli-{preset_key}-{stamp}",
        title=cfg["title"],
        experiment_type=cfg["experiment_type"],
        dataset_path=cfg["dataset"],
        experiment_date=cfg["experiment_date"],
        require_external_publish=cfg["require_external_publish"],
    )
    return req, bool(cfg["inject_rework"])


def interactive_loop(ui: WorkbenchUI, auto_format: bool = False) -> None:
    """Interactive menu loop for SciGuard CLI workbench."""
    while True:
        print("\n=== 主菜单 ===")
        for key, cfg in PRESET_SCENARIOS.items():
            print(f"  [{cfg['menu_key']}] {cfg['label']} (--demo {key})")
        print("  [6] 自定义实验数据（智能契约预检 -> LLM 自动对齐转换 -> 无缝运行）")
        print("  [7] 运维工具箱 (查看 Skills 版本 / 重置沙箱 / 查看最近输出)")
        print("  [0] 退出工作台")

        choice = input("\n请选择操作编号 [0-7]: ").strip()
        if choice == "0":
            ui.info("已安全退出 SciGuard 工作台。")
            break

        if choice == "7":
            while True:
                print("\n--- 运维工具箱 (Ops & Clean) ---")
                print("  [a] 查看当前激活 Skills 版本 (skills/active_version.json)")
                print("  [b] 一键重置清理 Docker 沙箱容器 (sandbox_reset)")
                print("  [c] 查看最近一次任务输出目录与核心指标")
                print("  [q] 返回主菜单")
                sub = input("请选择 [a/b/c/q]: ").strip().lower()
                if sub == "a":
                    ops_show_skill_version(ui)
                elif sub == "b":
                    ops_run_sandbox_reset(ui)
                elif sub == "c":
                    ops_show_latest_output(ui)
                elif sub == "q":
                    break
            continue

        if choice == "6":
            try:
                _handle_custom_task_flow(ui, auto_format=auto_format)
            except Exception as exc:  # noqa: BLE001 - keep the interactive menu available
                ui.error(f"自定义任务流程拦截或异常: {type(exc).__name__}: {exc}")
            continue

        preset_match = next((k for k, v in PRESET_SCENARIOS.items() if v["menu_key"] == choice), None)
        if preset_match:
            req, inject_rework = _build_preset_request(preset_match)
        else:
            ui.warn(f"无效选项: {choice}")
            continue

        try:
            engine = SciGuardEngine()
            res = run_task_with_live_tracker(ui, engine, req, inject_rework=inject_rework)
            handle_human_in_the_loop(ui, engine, res, auto_approve=False)
        except Exception as exc:  # noqa: BLE001 - report task failures at the CLI boundary
            ui.error(f"任务执行异常: {type(exc).__name__}: {exc}")


def _add_discover_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=("local", "zenodo", "figshare"), default="local")
    parser.add_argument("--query", action="append", default=[], help="Keyword or comma-separated keywords (repeatable)")
    parser.add_argument(
        "--domain", choices=("mechanics", "optics", "thermodynamics", "electromagnetism", "general"),
        default="general",
    )
    parser.add_argument("--dir", type=Path, help="Local source directory (defaults to the bundled fixtures)")
    parser.add_argument("--staging-dir", type=Path, default=BENCHMARKS_DIR / "staging")
    parser.add_argument("--catalog", type=Path, default=BENCHMARKS_DIR / "catalog.json")
    parser.add_argument("--max-results", "--limit", type=int, default=10, help="Maximum number of matching source records")
    parser.add_argument("--max-file-size-mb", type=float, default=10.0, metavar="MIB")
    parser.add_argument("--license", action="append", help="Override the license allowlist (repeatable or comma-separated)")
    parser.add_argument("--local-license", help="Declared license of files in a custom local directory")
    parser.add_argument("--dry-run", action="store_true", help="Search and print eligibility without staging or writing")


def _split_values(values: list[str]) -> list[str]:
    return [value for raw in values for item in raw.split(",") if (value := item.strip())]


def _run_discover(args: argparse.Namespace) -> int:
    query_args = {
        "keywords": _split_values(args.query), "domain": args.domain,
        "max_results": args.max_results, "max_file_size_mb": args.max_file_size_mb,
    }
    if args.license is not None:
        query_args["allowed_licenses"] = _split_values(args.license)
    if args.source == "figshare":
        query_args["allowed_extensions"] = list(FIGSHARE_EXTENSIONS)
    try:
        query = DiscoveryQuery.model_validate(query_args)
        if args.source in {"zenodo", "figshare"}:
            if args.dir is not None or args.local_license is not None:
                raise ValueError("--dir and --local-license apply only to the local source")
            source = FigshareSource() if args.source == "figshare" else ZenodoSource()
        else:
            directory = (args.dir or DATASETS_DIR).resolve()
            license_id = args.local_license
            if license_id is None and directory == DATASETS_DIR.resolve():
                license_id = "MIT"
            if license_id is None and args.license is not None and len(query.allowed_licenses) == 1:
                license_id = query.allowed_licenses[0]
            if not license_id or not license_id.strip():
                raise ValueError("Specify --local-license for a custom local directory")
            source = LocalDirectorySource(directory, license=license_id)
    except ValueError as exc:
        print(f"Invalid discovery configuration: {str(exc)!r}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Discovery source unavailable: {str(exc)!r}", file=sys.stderr)
        return 1

    try:
        if args.dry_run:
            candidates = source.search(query)
            print(f"Dry run | {len(candidates)} eligible candidate(s) from {source.source_name}")
            print(
                f"Filters | licenses={query.allowed_licenses!a} | extensions={query.allowed_extensions}"
                f" | size<={query.max_file_size_mb:g} MiB | max records={query.max_results}"
            )
            for candidate in candidates:
                print(
                    f"{candidate.external_id!a} | {candidate.license!a} | DISCOVERED"
                    f" | files={candidate.files!a}"
                )
            return 0
        pipeline = DiscoveryPipeline(args.staging_dir, args.catalog)
        manifests = pipeline.run(source, query)
    except (OSError, SecurityViolationError, ValueError) as exc:
        print(f"Discovery failed: {str(exc)!r}", file=sys.stderr)
        return 1

    record_count = len({(manifest.source, manifest.external_id) for manifest in manifests})
    counts = " | ".join(
        f"{status}={sum(manifest.status == status for manifest in manifests)}"
        for status in (DiscoveryStatus.VALIDATED, DiscoveryStatus.QUARANTINED, DiscoveryStatus.REJECTED)
    )
    print(f"{record_count} candidate(s) | {len(manifests)} outcome(s) | {counts}")
    for manifest in manifests:
        reasons = manifest.suitability.injection_alerts + manifest.suitability.rejection_reasons
        print(
            f"{manifest.dataset_id} | {manifest.external_id!a} | {manifest.license!a}"
            f" | {manifest.status} | {', '.join(reasons) or 'Passed static admission'!a}"
        )
    print(f"Catalog written to {str(pipeline.catalog_path)!a}")
    return 0


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--template", choices=sorted(set(TEMPLATES) - {"youngs_modulus_optical_lever"}),
                        help="Explicit single-table physical experiment for a validated catalog entry")
    parser.add_argument("--structured-planning", action="store_true",
                        help="Use the candidate ledger and block unresolved model selections")
    parser.add_argument("--catalog", type=Path, default=BENCHMARKS_DIR / "catalog.json")
    parser.add_argument("--dataset-id", required=True, help="Exact ID of a VALIDATED manifest")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR, help="Base directory for analysis results")
    parser.add_argument("--experiment-date", metavar="YYYY-MM-DD")
    parser.add_argument("--skill-version", metavar="VERSION", help="Use an installed skill version for this task")
    parser.add_argument("--experiment-name", metavar="TEXT", help="Descriptive experiment name (defaults to the catalog title)")
    parser.add_argument("--context", metavar="TEXT", help="Advisory physical background or control-variable description")
    parser.add_argument("--staging-dir", type=Path, help="Explicit root for payloads outside the catalog directory")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare and check the input before model execution")
    parser.add_argument(
        "--auto-format", action="store_true", default=argparse.SUPPRESS,
        help="Normalize a catalog thermometry table in its prepared copy before intake",
    )
    parser.add_argument(
        "--static-param", action="append", default=[], metavar="NAME=VALUE:UNIT[:U_B]",
        help="Human-confirmed scalar and optional standard Type B uncertainty in the same unit (repeatable)",
    )


def _parse_static_params(entries: list[str]) -> StaticParameters:
    params: StaticParameters = {}
    for entry in entries:
        name, sep, payload = entry.partition("=")
        parts = payload.split(":")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,31}", name) or len(parts) not in (2, 3):
            raise ValueError("--static-param must use NAME=VALUE:UNIT[:U_B]")
        if name in params:
            raise ValueError(f"Duplicate --static-param {name!r}")
        param = StaticPhysicalParameter(
            value=float(parts[0]), unit=parts[1], u_b=float(parts[2]) if len(parts) == 3 else None,
        )
        params[name] = param
    return params


def _run_catalog_task(args: argparse.Namespace) -> int:
    try:
        skill_version = args.skill_version
        if skill_version is not None:
            validate_task_id(skill_version)
            if not resolve_safe_task_child(SKILLS_DIR, skill_version, kind="skill version").is_dir():
                raise ValueError(f"Skill version {skill_version!r} does not exist under {SKILLS_DIR}")
        static_params = _parse_static_params(args.static_param)
        experiment_date = None
        if args.experiment_date is not None:
            experiment_date = date.fromisoformat(args.experiment_date)
            if experiment_date.isoformat() != args.experiment_date:
                raise ValueError("--experiment-date must be YYYY-MM-DD")
        catalog = args.catalog.absolute()
        if catalog.resolve(strict=True) != catalog:
            raise SecurityViolationError("Catalog must be a real file without parent traversal")
        document = json.loads(catalog.read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict) or not isinstance(document.get("records"), list):
            raise TypeError("Catalog has no records list")
        matching = [
            entry for entry in document["records"] if isinstance(entry, dict) and entry.get("dataset_id") == args.dataset_id
        ]
        if not matching:
            raise ValueError(f"Dataset ID not found in catalog: {args.dataset_id}")
        if len(matching) != 1:
            raise ValueError(f"Ambiguous dataset ID in catalog: {args.dataset_id}")
        manifest = DiscoveredDatasetManifest.model_validate(matching[0])
        staging = args.staging_dir or (
            BENCHMARKS_DIR / "staging" if catalog.parent == BENCHMARKS_DIR else catalog.parent
        )
        pipeline = DiscoveryPipeline(staging, catalog)
        if pipeline.staging_dir == pipeline.staging_dir.parent:
            raise SecurityViolationError("Staging directory cannot be a filesystem root")
        prepared_root = (BENCHMARKS_DIR / "staging" if catalog.parent == BENCHMARKS_DIR else catalog.parent) / "prepared"
        if ".." in args.output_dir.parts:
            raise SecurityViolationError("Output directory must not contain parent traversal")
        outputs = args.output_dir.absolute()
        if manifest.status == DiscoveryStatus.VALIDATED and manifest.staged_path is not None:
            raw = Path(manifest.staged_path)
            if any(raw.is_relative_to(root.resolve()) for root in (outputs, OUTPUTS_DIR)):
                raise SecurityViolationError("Writable output root would expose the raw discovery input")
        request = pipeline.to_task_request(
            manifest, experiment_date, input_root=prepared_root, static_params=static_params,
            template_id=args.template,
            experiment_name=args.experiment_name, experiment_context=args.context, experiment_input_source="cli",
            auto_format=args.auto_format,
        )
        if getattr(args, "structured_planning", False):
            request.metadata["structured_planning"] = True
        assert request.manifest_path is not None
        read_roots = [Path(request.manifest_path).parent]
        task_output = (outputs / request.task_id).resolve()
        if any(task_output.is_relative_to(root) or root.is_relative_to(task_output) for root in read_roots):
            raise SecurityViolationError("Task output overlaps the prepared input mount")
        preparation = SciGuardEngine(
            extra_read_roots=read_roots, outputs_dir=outputs, skill_version=skill_version, prepare_only=True,
        )
        boundary = preparation.orchestrator.inspect_intake_boundaries(request)
        if boundary["hard_blocked"] or boundary["clarification_questions"]:
            message = "SOP-01 blocked discovery input: " + ", ".join(boundary["issues"])
            required = get_default_registry().get(request.experiment_type).required_columns
            if missing := sorted(required - set(boundary["fieldnames"])):
                headers = request.metadata.get("catalog_original_headers", boundary["fieldnames"])
                message += f" | Missing required columns: {missing!r} | Original headers: {headers!r}"
                if not args.auto_format:
                    message += " | Retry by adding --auto-format to the run command."
            raise ValueError(message)

        if args.prepare_only and args.template:
            plan, _, _ = preparation.modeling_planner.plan(
                request.experiment_type, request.dataset_path, static_params=request.static_params,
            )
            print(f"Template {args.template} | sha256={plan.template_sha256}")
        print(f"Ready | dataset={manifest.dataset_id!a} | task={request.task_id} | rows={boundary['row_count']}")
        print(f"Canonical CSV: {request.dataset_path}")
        print(f"Provenance: {request.manifest_path}")
        if args.prepare_only:
            if request.experiment_name is not None:
                print(f"Experiment name: {request.experiment_name!r}")
            if request.experiment_context is not None:
                print(f"Experiment context: {request.experiment_context!r}")
            return 0

        engine = SciGuardEngine(extra_read_roots=read_roots, outputs_dir=outputs, skill_version=skill_version)
        ui = WorkbenchUI(force_plain=args.plain)
        result = run_task_with_live_tracker(ui, engine, request)
        handle_human_in_the_loop(ui, engine, result)
        return 0 if result.final_state == TaskState.COMPLETED else 1
    except (OSError, SciGuardError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Run failed: {str(exc)!r}", file=sys.stderr)
        return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SciGuard Interactive CLI Workbench")
    parser.add_argument(
        "--demo",
        choices=list(PRESET_SCENARIOS.keys()),
        help="Non-interactive smoke/demo run for a preset scenario",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve PENDING_APPROVAL in --demo mode",
    )
    parser.add_argument(
        "--auto-format",
        action="store_true",
        help="Automatically infer mapping and export normalized CSV without manual mapping confirmation",
    )
    parser.add_argument("--ops-status", action="store_true", help="Show active skill version and latest output")
    parser.add_argument("--sandbox-reset", action="store_true", help="Run sandbox_reset script and exit")
    parser.add_argument("--latest", action="store_true", help="Show latest task output summary and exit")
    parser.add_argument("--plain", action="store_true", help="Force pure-stdlib plain text UI fallback")
    subcommands = parser.add_subparsers(dest="command")
    _add_discover_arguments(subcommands.add_parser("discover", help="Discover and inspect public tabular datasets"))
    _add_run_arguments(subcommands.add_parser("run", help="Prepare or analyze a validated catalog dataset"))
    add_review_arguments(subcommands.add_parser("review", help="Independently review public delivery artifacts"))
    add_evolve_arguments(subcommands.add_parser("evolve", help="Propose, evaluate and monitor skill versions"))
    add_autofix_arguments(subcommands.add_parser("autofix", help="Repair code defects in an isolated worktree"))
    args = parser.parse_args(argv)
    if args.command == "evolve" and args.evolve_action == "propose" and args.review_report is None and args.candidate_version is None:
        parser.error("evolve propose requires --candidate-version without --review-report")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "discover":
        return _run_discover(args)
    if args.command == "run":
        return _run_catalog_task(args)
    if args.command == "evolve":
        return run_evolve(args)
    if args.command == "review":
        return run_review(args)
    if args.command == "autofix":
        return run_autofix_cli(args)
    ui = WorkbenchUI(force_plain=args.plain)
    ui.banner()

    if args.ops_status:
        ops_show_skill_version(ui)
        ops_show_latest_output(ui)
        return 0
    if args.sandbox_reset:
        ops_run_sandbox_reset(ui)
        return 0
    if args.latest:
        ops_show_latest_output(ui)
        return 0

    if args.demo:
        req, inject_rework = _build_preset_request(args.demo)
        engine = SciGuardEngine()
        res = run_task_with_live_tracker(ui, engine, req, inject_rework=inject_rework)
        res = handle_human_in_the_loop(ui, engine, res, auto_approve=args.auto_approve)
        return 0 if res.final_state in {TaskState.COMPLETED, TaskState.CLARIFYING, TaskState.PENDING_APPROVAL} else 1

    interactive_loop(ui, auto_format=args.auto_format)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
