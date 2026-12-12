# SciGuard

SciGuard is an auditable framework for analyzing experimental physics data. It coordinates role-scoped analysis agents, applies deterministic metrology checks, and runs numerical scripts in a hardened Docker sandbox. Researchers can trace a reported measurement to its inputs, the applicable rule version, and the independent audit.

For opt-in structured model selection, experiment input tables, and offline verification, see the [planning and experiment guide](docs/structured-planning.md) and [architecture decision](docs/adr/0001-planning-and-experiments.md).

## Four-level microkernel and two layers of isolation

```mermaid
flowchart TB
    L0["L0 Human · submit tasks and approve publication"]
    subgraph host["Outer isolation · host microkernel"]
        L1["L1 Orchestrator · validate inputs and schedule the DAG"]
        L2["L2 Auditor · independently check results and order rework"]
        L3["L3 Workers · rules, modeling, computation, reporting"]
        GW["ToolGateway · role permissions, path limits, leases, budgets, audit log"]
        L1 -->|SOP state transitions| L3
        L3 -->|evidence and draft| L2
        L2 -->|rework| L1
        L1 --> GW
        L2 --> GW
        L3 --> GW
    end
    subgraph inner["Inner isolation · ephemeral Docker container"]
        IN["Read-only dataset and script mounts"]
        RUN["Non-root scientific Python · no network"]
        OUT["Task-scoped results and plots"]
        IN --> RUN --> OUT
    end
    L0 --> L1
    L2 -->|verified draft for review| L0
    GW -->|request sandbox execution| IN
    OUT -->|read result artifacts| GW
```

The kernel enforces SOP-01 through SOP-07 with a finite-state machine and generation-fenced leases. The gateway confines file access to configured roots, opens the instrument ledger in read-only SQLite mode, and records redacted JSONL audit events. External publication requires an expiring HMAC-SHA256 approval token bound to the exact report payload and revision.

The `sciguard-sandbox:v1` image contains NumPy, SciPy, pandas, Matplotlib, and SymPy. The container runs with a read-only root filesystem, dropped capabilities, a non-root UID and GID, and CPU, memory, process, and wall-time limits. Sandbox execution requires a locally available image.

## Deterministic metrology

SciGuard uses `Decimal` for uncertainty rounding and precision alignment. Compound SI unit checks enforce dimensional compatibility and consistent scale conversion. For indirect measurements, the sandbox uses SymPy to differentiate the declared formula, evaluate sensitivity coefficients, and combine the uncertainty contributions. An independent sandbox audit rechecks the calculation and report consistency.

## Frozen-gate skill evolution

The proposer can generate changes to a candidate skill version. A frozen promotion policy binds evaluation thresholds and keeps the development and holdout fixtures isolated. The gatekeeper evaluates a candidate against that policy before promotion. Canary monitoring uses version-scoped evidence to trigger rollback when required and reports `INSUFFICIENT_EVIDENCE` when there is too little data to decide.

```powershell
sciguard evolve propose --candidate-version v1.1-auto --log logs/task_example.jsonl --focus "Align model rationale and summarize cross-channel peak trends" --dry-run
sciguard evolve gate --freeze-only
sciguard evolve monitor --target-version v1.1-auto --log-dir logs --dry-run
```

Run `propose` without `--dry-run` to generate a candidate skill pack and a manifest with token usage and estimated cost. `sciguard evolve` loads the local `.env`, and exported environment variables take precedence. Run `sciguard evolve gate --candidate-version v1.1-auto` to compare the candidate with the active baseline on the frozen development and holdout splits. Use `--base-version`, `--dev-set`, and `--holdout-set` to select other baselines and split files. The default splits each include two synthetic physics datasets and four safety or governance cases.

The three preview commands above run locally without model calls. Monitor dry runs report `ROLLBACK_TRIGGERED` when the evidence crosses a rollback threshold. A live monitor applies that decision only to the active version.

## Open data discovery

`sciguard discover` searches local tables and public Zenodo or Figshare dataset records. Both remote adapters use public APIs without an API key and share HTTPS validation, bounded retries, streaming size limits, checksum verification, and atomic staging. Every source feeds the same pipeline for SHA-256, static table inspection, and injection quarantine. Catalog records retain the source identifier, license, and available DOI and remote MD5. See the [benchmark admission protocol](benchmarks/README.md).

```sh
sciguard discover --query pendulum,clean
sciguard discover --source zenodo --query pendulum --domain mechanics --dry-run
sciguard discover --source figshare --query pendulum --domain mechanics --limit 5 --dry-run
sciguard discover --source figshare --query pendulum --domain mechanics --limit 5
```

The first command uses bundled fixtures. Remote `--dry-run` requests metadata and previews candidates before any downloads or catalog writes. Figshare searches datasets, then fetches public article details. Explicit `--query` terms take priority for search. With no query, `--domain` supplies the fallback term. The catalog retains the domain in either case. Figshare downloads start on its HTTPS hosts and allow up to five checked redirects to Figshare or approved R2 and S3 storage. `--limit` is an alias for `--max-results`. Harvard Dataverse and OpenML remain scheduled for later phases.

```sh
sciguard run --catalog benchmarks/catalog.json --dataset-id '<dataset-id>' --prepare-only
sciguard run --catalog benchmarks/catalog.json --dataset-id '<dataset-id>' --skill-version v1.0 --prepare-only
sciguard run --dataset-id '<dataset-id>' --experiment-name 'C3S Isothermal Calorimetry' --context 'Six channels represent milling times from 3 s to 240 s.' --prepare-only
```

Use the exact ID printed for a validated dataset. Preparation checks the raw checksum, writes a separate UTF-8 CSV with its provenance, then runs the deterministic SOP-01 checks. The command with `--prepare-only` needs no model credentials. Running without the flag starts the configured analysis workflow.

`--skill-version` pins this task to an installed directory under `skills/`. The default comes from `skills/active_version.json`, which the command reads for version selection.

`--experiment-name` defaults to the validated catalog title, including Zenodo and Figshare titles. Preparation records the effective name, context and their sources in `provenance.json`. Each field accepts up to 500 characters and is screened for prompt-injection patterns. Modeling and reporting use this background to describe the experiment and its controls. Numerical probe results and independent residual checks govern the analysis. Supply any physical constants or Type B uncertainty through `--static-param` or the relevant data columns.

For a pendulum with a human-confirmed length, add `--static-param L=0.373:m:0.001` to record the length and its standard Type B uncertainty in the same unit. Use `L=0.373:m` when no length uncertainty was supplied. The sandbox fits damped oscillations to irregular measurements and uses SymPy to propagate uncertainty through the small-angle, weak-damping estimate `g = omega² L`.

## Installation and offline tests

Use Python 3.11 or later and Docker with Linux containers. Create and activate a virtual environment, then install SciGuard and its development dependencies.

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On POSIX systems, activate the environment with `source .venv/bin/activate`. Install dependencies and build the sandbox image in a setup environment where downloading packages is permitted.

```sh
docker build -t sciguard-sandbox:v1 -f docker/Dockerfile.sandbox .
```

With Docker running and the image already available locally, run the full suite. The suite needs no LLM credentials. Zenodo and Figshare tests inject offline HTTP responses, and Docker tests use local containers with networking disabled.

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check src tests
```

On POSIX systems, run `pytest -v` and `ruff check src tests` in the activated environment. Use `sciguard --help` for the CLI entry point.

## License

[MIT](LICENSE)
