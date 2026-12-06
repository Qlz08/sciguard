# SciGuard

**SciGuard** is an auditable multi-agent scientific data analysis, metrology verification, and sandboxed computation framework.

## Key Capabilities

- **Deterministic Microkernel (`sciguard.kernel`)**: Server-enforced finite state machine (`SOP-01` through `SOP-07`), acyclic DAG orchestration, generation-fenced leases, HMAC-SHA256 `ApprovalToken` gating, budget circuit breakers, and regex-redacted JSONL audit logging.
- **Hardened Docker Computation Sandbox**: Executes untrusted numerical scripts in ephemeral `--network none --read-only` containers (`sciguard-sandbox:v1`) with strict CPU, memory (`256m`), PID, and timeout limits plus CJK/physics symbol plotting support.
- **Metrology & SI Unit Engine (`sciguard.metrology`)**: Deterministic `Decimal` uncertainty rounding (`[V3-CL-05]`), compound SI unit parsing and dimensional compatibility validation, multi-table dataset bundle classification, and shared host-vs-sandbox report consistency verification.
- **Multi-Role Agents & Experiment Plugins (`sciguard.agents`, `sciguard.experiments`)**: Role-scoped separation across `OrchestratorAgent`, `RuleAgent`, `ModelingPlannerAgent`, `ComputeAgent`, `ReportAgent`, and independent read-only `AuditorAgent`.
- **Frozen-Gate Evolver (`sciguard.evolver`)**: Safety-redlined prompt evolution with immutable dev/holdout separation and Canary rollback monitoring (`INSUFFICIENT_EVIDENCE` zero-denominator guard).
- **Open-Science Dataset Discovery (`sciguard.discovery`)**: Pluggable repository connector abstractions and offline admission gates for curating reproducible benchmark catalogs (`benchmarks/catalog.schema.json`).

## Architecture Layout

```text
src/sciguard/
├── kernel/        # config, schemas, state_machine, audit_log, gateway, sandbox, engine, llm_client
├── agents/        # orchestrator, rule_agent, modeling_planner, compute_agent, auditor, report_agent
├── metrology/     # Decimal rounding, SI unit parser, modeling probe, bundle tools, runtime builders
├── tools/         # ToolGateway-mediated role-scoped tools & registry
├── experiments/   # Declarative experiment registry & hybrid detector
├── evolver/       # Proposer, Gatekeeper, Monitor/Rollback
├── discovery/     # Open-science repository connectors & DatasetAdmissionGate
└── cli/           # Interactive CLI workbench (`sciguard`)
```

## Quickstart

### 1. Create a virtual environment and install

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\pip.exe install -e ".[dev]"
# POSIX:
# .venv/bin/pip install -e ".[dev]"
```

### 2. Configure environment (optional for offline tests)

```bash
cp .env.example .env
# Edit .env with your OpenAI-compatible LLM credentials when running live tasks
```

### 3. Prepare the hardened Docker sandbox image

```bash
docker build -t sciguard-sandbox:v1 -f docker/Dockerfile.sandbox .
```

### 4. Run offline & local-Docker verification tests (zero LLM calls)

```bash
pytest -v
```

### 5. Launch CLI workbench

```bash
sciguard --help
```

## License

MIT License — see [LICENSE](LICENSE).
