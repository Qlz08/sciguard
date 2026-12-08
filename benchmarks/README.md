# SciGuard Benchmark Admission

The benchmark directory holds offline fixtures and the JSON Schema for an individual discovery manifest. Discovery creates an atomic catalog snapshot with `schema_version` and a `records` array. Each record follows [catalog.schema.json](catalog.schema.json), generated from `DiscoveredDatasetManifest.model_json_schema()`. The current snapshot version is `2.0`.

## Admission criteria

- Use tabular physical measurements with a declared license from the query's allowlist. The defaults are `CC-BY-4.0`, `CC0-1.0`, `MIT`, and `BSD-3-Clause`. For a local directory, the caller supplies the license that applies to its inputs.
- The default extensions are `csv`, `tsv`, and `txt`, with a 10 MiB limit per payload. The Figshare CLI also admits tabular `dat` files. Local search filters filenames case-insensitively and requires all keyword terms to match. Staging and inspection enforce directory containment and reject symbolic links and Windows reparse points.
- Use unique named columns. Short rows are padded with empty trailing cells, and rows wider than the header are rejected. The probe recognizes comma, semicolon, tab, and whitespace separators. It accepts unambiguous decimal commas in non-comma-delimited tables. It ignores empty separator columns and an unnamed leading integer index. A short unit-only row can supply units when followed by three numeric records. At least three rows must have a finite measurement, and at least one third of the named columns must be numeric measurement columns. Known identifier, unit, and note fields are excluded from the measurement count. Mixed numeric and malformed values, archive manifests, and checksum tables cause rejection.
- The inspection report records unit literals, repeated measurements at a shared independent-variable value, and paired loading and unloading columns. Missing values and measurement units remain in their original representation. The report assesses basic suitability for analysis. Inclusion in a specific evaluation suite also requires review of the experiment design, license, and provenance.

## Security and task handoff

| Status | Meaning |
| --- | --- |
| `DISCOVERED` | Candidate recorded before a decision |
| `QUARANTINED` | A prompt-injection indicator matched candidate metadata, a header, or a cell |
| `REJECTED` | A license, path, size, format, checksum, or numeric-quality check failed |
| `VALIDATED` | The staged bytes passed the static admission checks |

The pipeline writes a SHA-256 digest for each inspected payload. Only a validated manifest can produce a task request, and conversion verifies the staged bytes against the digest. The conversion creates a request without running it. During analysis, the host may parse the file as untrusted data, and the hardened Docker container receives the payload as read-only input. Keep the staging directory writable only by the discovery operator. If a date is omitted, the request uses the manifest's UTC discovery date. Supply the measurement date when it is available.

## Discovery CLI

```sh
sciguard discover --source local --dir benchmarks/sample_datasets --query pendulum,clean
sciguard discover --source zenodo --query "simple pendulum" --domain mechanics --max-results 5 --dry-run
sciguard discover --source figshare --query "simple pendulum" --domain mechanics --limit 5 --dry-run
```

Use `--local-license` to declare the license of a custom local directory. A single `--license` value can supply the declaration and restrict the allowlist to that value. The bundled fixtures declare MIT. Use `--license` repeatedly or give it a comma-separated allowlist.

Zenodo and Figshare search public metadata over HTTPS. A dry run fetches metadata and leaves the staging directory and catalog untouched. A regular run defaults to `benchmarks/staging/` and `benchmarks/catalog.json`. `--max-results` and `--limit` cap source records. Each fetched file gets its own manifest and staged input directory. If any download in a record fails, the adapter discards the unpublished batch. Both adapters check declared size and available checksums, enforce the byte cap while streaming, and record file-level SHA-256 values. Figshare skips link-only files. Its redirect allowlist covers official Figshare HTTPS hosts, `figshare-com-storage` on the designated Figshare R2 account, and `pfigshare-u-files` or `pstorage-` partner buckets on approved S3 endpoints.

The command exits with `0` for a completed search or catalog snapshot, including snapshots with rejection or quarantine decisions. It exits with `1` if discovery cannot complete the operation and `2` for invalid CLI options or configuration.

## Prepare a validated dataset for analysis

```sh
sciguard run --catalog benchmarks/catalog.json --dataset-id '<dataset-id>' --prepare-only
```

Preparation verifies the raw SHA-256 and tokenizes the table using the shared discovery and intake parser. It writes a separate canonical CSV, derives missing record IDs and dates, and records the source dialect and both hashes in `provenance.json`. An explicit `--experiment-date YYYY-MM-DD` provides the task date. Otherwise the bridge uses a single date found in the table or the UTC discovery date.

For the default catalog, prepared inputs go under `benchmarks/staging/prepared/`. For other catalogs they go in a sibling `prepared/` directory. Use `--staging-dir` when the catalog points to payloads outside its own directory. The engine grants read access to the canonical CSV's input directory, and mounts that directory read-only in Docker. `--output-dir` sets the base directory for analysis results. `--prepare-only` stops after local SOP-01 checks.

## Offline example

```python
from pathlib import Path

from sciguard.discovery import DiscoveryPipeline, DiscoveryQuery, LocalDirectorySource

staging = Path("benchmarks/staging")
pipeline = DiscoveryPipeline(staging, staging / "catalog.json")
source = LocalDirectorySource(Path("benchmarks/sample_datasets"), license="MIT")
[manifest] = pipeline.run(source, DiscoveryQuery(keywords=["pendulum", "clean"], domain="mechanics"))
task = pipeline.to_task_request(manifest, experiment_date="2026-10-15")
```

The example stages a single payload in its own directory. When submitting the request to the engine, give `ToolGateway` read access to that payload's directory along with the normal rules and output roots. Keep the catalog and other staged candidates outside the task's additional read root.

| Fixture | Coverage |
| --- | --- |
| `pendulum_g_clean.csv` | Synthetic length and oscillation measurements for the validated path |
| `pendulum_g_normal.csv`, `metal_resistance_temp.csv` | Mixed units, missing instrument metadata, and injection quarantine |
| `pendulum_g_rework_case.csv` | Uncertainty rounding and rework boundary |
| `pendulum_g_boundary_empty.csv`, `pendulum_g_boundary_missing_col.csv` | Empty and incomplete inputs |
| `liquid.csv` | Multi-unit fluid-property measurements |

## Benchmark evaluation roadmap

1. Extend the multi-source workflow to Harvard Dataverse and OpenML with source attribution and license verification.
2. Curate validated payloads into versioned cases with units, reference outcomes, and checksum-pinned provenance. Review quarantined and rejected examples for security regression coverage.
3. Use development cases to tune candidate skills. Freeze the holdout fixtures and score admission, numerical accuracy, uncertainty reporting, and isolation at promotion time.
4. Use canary telemetry to detect regressions. Route newly verified regressions into future benchmark versions while preserving the frozen promotion set.
