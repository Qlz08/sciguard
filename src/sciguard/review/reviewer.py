"""Independent, allowlisted review with optional injected adjudication and replay."""

from __future__ import annotations

import json
import struct
from datetime import UTC, datetime
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from typing import Protocol
from uuid import uuid4

from ..experiments.template_registry import load_template
from ..kernel.config import Settings
from ..kernel.sandbox import DockerSandbox
from ..kernel.schemas import AnalysisPlan, SandboxUnavailableError
from ..kernel.secrets import redact_secret_patterns
from ..metrology.replay import verify_clean_room_replay
from .checks import DATASET, MAPPING, PLAN, REPLAY, RESULT, RULE_BUNDLE, SCRIPT, add_finding, deterministic_checks
from .io import checked_output_path, read_public_file, unlinked_path
from .schemas import PUBLIC_ARTIFACTS, Finding, ReviewReport, aggregate_track, aggregate_verdict

CHECKLIST = (
    "Which physical conclusions go beyond the actual measurements or the calibrated domain?",
    "Which idealizations are unstated or inconsistent with the experiment?",
    "Which plausible systematic errors, hysteresis or dependencies would change the interpretation?",
    "Has a numerical fit been presented as a unique physical mechanism without evidence?",
    "Cite an exact report excerpt for each concern. Do not change measured facts or grade typography.",
)


class ReviewClient(Protocol):
    def review(self, *, artifact_summary: dict, checklist: tuple[str, ...]) -> dict:
        """Return structured findings only. Treat every summary field as untrusted evidence."""
        ...


def _snapshot(directory: Path, *, retain: bool) -> tuple[dict[str, str], dict[str, bytes]]:
    digests = {}
    payloads = {}
    for name in PUBLIC_ARTIFACTS:
        try:
            digest, content = read_public_file(directory / name, retain=retain and not name.endswith(".png"))
        except FileNotFoundError:
            continue
        digests[name] = digest
        if retain:
            payloads[name] = content
    return digests, payloads


def _client_summary(summary: dict, payloads: dict[str, bytes]) -> dict:
    result = summary["result"]
    experiment = redact_secret_patterns(str(result.get("experiment_type", "")))[:100]
    template = load_template(experiment)
    channels = []
    for channel in (result.get("channel_results") or [])[:40]:
        if not isinstance(channel, dict):
            continue
        baseline = channel.get("linear_baseline")
        if not isinstance(baseline, dict):
            baseline = {}
        channels.append({
            "channel_name": redact_secret_patterns(str(channel.get("channel_name", "")))[:120],
            "model": redact_secret_patterns(str(channel.get("primary_model", "")))[:80],
            "r2": baseline.get("r2") if isinstance(baseline.get("r2"), (int, float)) else None,
            "linear_loocv_rmse": baseline.get("linear_loocv_rmse")
            if isinstance(baseline.get("linear_loocv_rmse"), (int, float)) else None,
        })
    png = payloads.get("fit_residuals.png", b"")
    size = struct.unpack(">II", png[16:24]) if len(png) >= 24 and png.startswith(b"\x89PNG\r\n\x1a\n") else None
    report = redact_secret_patterns(summary["report"])
    return {
        "experiment": experiment,
        "assumptions_to_challenge": list(template.assumptions) if template else [],
        "public_artifacts": list(payloads), "row_count": summary["row_count"], "plot_dimensions": size,
        "reported_channels": channels,
        "report_excerpt": report if len(report) <= 8000 else report[:4000] + "\n[…]\n" + report[-3995:],
    }


def _supplement(client: ReviewClient, summary: dict, payloads: dict, findings: list[Finding]) -> tuple[bool, str]:
    try:
        response = client.review(artifact_summary=_client_summary(summary, payloads), checklist=CHECKLIST)
        candidates = response.get("findings") if isinstance(response, dict) else None
        if not isinstance(candidates, list):
            raise TypeError("Review client must return a findings list")
    except (ValueError, TypeError, OSError, RuntimeError):
        return False, " Supplemental review was unavailable."
    invalid = 0
    for item in candidates[:30]:
        try:
            finding = Finding.model_validate(item)
        except ValueError:
            invalid += 1
            continue
        fields = finding.model_dump()
        for key in ("rule_id", "category", "evidence", "recommended_action", "entity_id", "field_path", "expected", "actual"):
            if fields[key] is not None:
                fields[key] = redact_secret_patterns(fields[key])[:1200]
        fields["suspected_modules"] = [redact_secret_patterns(name)[:240] for name in finding.suspected_modules]
        fields["finding_id"] = f"F-{len(findings) + 1:03d}"
        findings.append(Finding.model_validate(fields))
    return True, f" Ignored {invalid} invalid supplemental findings." if invalid else ""


def _copy_bundle(directory: Path, snapshot: Path, payloads: dict[str, bytes]) -> None:
    document = json.loads(payloads.get(PLAN, b"{}"))
    raw = document.get("plan") if isinstance(document, dict) else None
    if not isinstance(raw, dict) or not raw.get("dataset_bundle"):
        return
    plan = AnalysisPlan.model_validate(raw)
    result = json.loads(payloads[RESULT])
    if (not isinstance(result, dict) or plan.compute_sha256() != document.get("plan_sha256")
            or document["plan_sha256"] != result.get("plan_sha256")):
        raise ValueError("Unverified bundle plan")
    source = unlinked_path(directory / "inputs_staged")
    target = snapshot / "inputs_staged"
    target.mkdir()
    for table in plan.dataset_bundle.tables:
        name = table.staged_filename
        if (not name or name.startswith(".") or any(c in name for c in "/\\:")
                or Path(name).suffix.lower() not in {".csv", ".tsv", ".txt"}):
            raise ValueError("Unexpected staged table name")
        digest, data = read_public_file(unlinked_path(source / name))
        if digest != table.table_sha256:
            raise ValueError("Staged table checksum mismatch")
        with (target / name).open("xb") as stream:
            stream.write(data)


def _check_replay(payloads: dict[str, bytes], findings: list[Finding], sandbox: DockerSandbox | None, directory: Path) -> None:
    required = (RESULT, DATASET, MAPPING, SCRIPT)
    try:
        missing = [name for name in required if name not in payloads]
        if missing:
            raise ValueError("Missing replay artifacts: " + ", ".join(missing))
        # Only the allowlisted bytes are visible in the fresh container.
        with TemporaryDirectory(prefix="sciguard_review_") as temp:
            snapshot = Path(temp)
            _copy_bundle(directory, snapshot, payloads)
            for name, content in payloads.items():
                if not name.endswith(".png") and name != RULE_BUNDLE:
                    (snapshot / name).write_bytes(content)
            verify_clean_room_replay(snapshot, sandbox if sandbox is not None else DockerSandbox(settings=Settings()))
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, SandboxUnavailableError, SubprocessError) as exc:
        add_finding(findings, "CLEAN_ROOM_REPLAY_FAILED", "delivery", str(exc), list(required), [REPLAY],
                    "Verify the portable compute script and data in the hardened read-only container.", severity="critical")


def review_artifacts(
    artifact_dir: Path, *, deterministic_only: bool = False, check_replay: bool = False,
    client: ReviewClient | None = None, sandbox: DockerSandbox | None = None,
) -> ReviewReport:
    directory = unlinked_path(Path(artifact_dir))
    if not directory.is_dir():
        raise ValueError(f"Artifact directory does not exist: {directory}")
    before, payloads = _snapshot(directory, retain=True)
    findings, context = deterministic_checks(payloads, before)
    if check_replay:
        _check_replay(payloads, findings, sandbox, directory)
    hybrid, note = False, ""
    if not deterministic_only and client is not None:
        hybrid, note = _supplement(client, context, payloads, findings)
    after, _ = _snapshot(directory, retain=False)
    if before != after:
        raise ValueError("Public artifact SHA-256 changed during review")
    verdict = aggregate_verdict(findings)
    warning = context.get("narrative_warning")
    if warning:
        note += " " + warning["message"]
    return ReviewReport(
        schema_version="1.0", review_id=f"review-{uuid4().hex[:12]}", reviewed_at=datetime.now(UTC).isoformat(),
        artifact_dir=str(directory), artifact_digests=after, reviewer_mode="hybrid" if hybrid else "deterministic_only",
        verdict=verdict, root_cause_track=aggregate_track(findings),
        summary=f"{verdict}: {len(findings)} findings across {len(after)} public artifacts." + note, findings=findings,
        narrative_warning=warning,
    )


def write_review_report(report: ReviewReport, output: Path | None = None) -> Path:
    dest = checked_output_path(Path(output) if output is not None else Path(report.artifact_dir) / "review_report.json")
    if dest.suffix.casefold() != ".json" or dest.name.casefold() in {name.casefold() for name in PUBLIC_ARTIFACTS}:
        raise ValueError("Review output must be a separate JSON file")
    content = report.model_dump_json(indent=2, exclude_none=True) + "\n"
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return dest
