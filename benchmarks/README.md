# SciGuard Open Benchmark Protocol

`benchmarks/` defines the open-science dataset evaluation protocol, catalog schema (`catalog.schema.json`), and sanitized offline sample fixtures (`sample_datasets/`).

## Dataset Admission Standards

Every dataset discovered via `sciguard.discovery` must pass `DatasetAdmissionGate` before entering a benchmark suite:

1. **Approved Open License**: `CC-BY-4.0`, `CC0-1.0`, `MIT`, `BSD-3-Clause`, `Apache-2.0`, or `ODC-BY-1.0`.
2. **Cryptographic Provenance**: SHA-256 checksum recorded alongside provider identifier (`zenodo`, `figshare`, `dryad`, `dataverse`, `openml`, or `local_sample`) and optional DOI.
3. **Tabular Integrity**: Non-empty header row, at least `min_rows >= 3`, and at least one parseable numeric measurement column.
4. **Prompt-Injection Hygiene**: Titles and descriptions containing injection directives are rejected; untrusted CSV text fields are flagged for quarantine.
5. **No Silent Unit / Metadata Fabrication**: Unit annotations and missing instrument IDs are preserved verbatim for metrology-aware evaluation.

## Offline Sample Fixtures (`benchmarks/sample_datasets/`)

| File | Purpose |
|---|---|
| `pendulum_g_normal.csv` | Simple pendulum baseline with unit conversion, missing `device_id`, Grubbs outlier, and injection note |
| `pendulum_g_rework_case.csv` | Boundary uncertainty rounding case (`[V3-CL-05]`) |
| `pendulum_g_boundary_empty.csv` | Empty dataset boundary interception fixture |
| `pendulum_g_boundary_missing_col.csv` | Missing required column boundary fixture |
| `metal_resistance_temp.csv` | Metal resistance vs. temperature linear regression fixture |
| `liquid.csv` | Multi-unit physical constants / fluid properties fixture |
