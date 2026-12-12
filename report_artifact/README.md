# Final-report reproduction package

This package contains the implementation snapshot, saved inputs, prompts, and archived evidence artifacts corresponding to the final course report. It covers ten labeled flight cases and eight completed cross-task pairs, reported as separate cohorts.

## Offline reproduction

Requirements: Python 3.10 or newer. No third-party packages or credentials are needed.

From the repository root:

```bash
python3 report_artifact/verify_report.py
```

Alternatively, from this directory:

```bash
python3 verify_report.py
```

The script resolves inputs relative to its own location, so both commands use the same files. Run Python normally, without `-O` or `PYTHONOPTIMIZE`, because the original report verifier uses assertions for its checks.

Successful reproduction prints:

```text
PASS: 10 labeled trajectories; 5 common valid pairs; exact McNemar p=1.0
PASS: 8 cross-task pairs; 16 valid terminals; 127/129 valid logical checkpoints
PASS: saved per-case costs, token counts and HTTP durations reproduce
Wrote data/recomputed_summary.json
```

The only generated file is `data/recomputed_summary.json`. It is excluded from Git and the checksum inventory; rerunning replaces it with the recomputed summary. The input files are unchanged.

## Inputs, output, and integrity

| Path | Role in reproduction |
| --- | --- |
| `data/report_inputs.json` | Saved per-case labels, predictions, resource totals, and cross-task call receipts used by the verifier. |
| `data/frozen_flight_metrics.json` | Frozen detection and paired-comparison aggregates checked against recomputed values. |
| `data/frozen_evidence_metrics.json` | Frozen AI semantic-audit aggregates; the saved early-audit summary is carried into the output. |
| `data/recomputed_summary.json` | Generated detection metrics, paired disagreements and McNemar test, resource totals, and archived early-audit summary. |
| `evidence/` | Archived experiment and AI-audit artifacts, included in checksum verification. |
| `prompts/` | Archived experimental prompts and protocols, included in checksum verification. |
| `source_code/` | Report implementation snapshot, tests, simulator resources, and dependency files. |
| `PROVENANCE.json` | Import provenance and packaging changes relative to the local report-source archive. |
| `ARTIFACT_SHA256.json` | SHA-256 inventory of published package files, excluding this inventory and generated outputs. |

The verifier checks the SHA-256 inventory in addition to the saved-output calculations. A missing file, changed checksum, or inconsistent statistic causes the command to fail. Retain the inventory when copying the package. Historical absolute paths inside archived JSON are preserved as provenance; the offline verifier uses the bundled inputs and does not dereference those paths.

## What is reproduced

- Detection counts and resource totals for the ten labeled flight cases.
- The five common valid pairs and exact two-sided McNemar result.
- Eight cross-task pairs, sixteen valid terminal outputs, and 127 valid logical checkpoint reviews out of 129.
- Saved per-case costs, token accounting, and HTTP durations. Costs use the historical saved rates rather than current provider prices or invoices.

The semantic-audit aggregates retain their AI-reference provenance. This command reproduces saved-output arithmetic and accounting, not independent annotation, semantic validation, fresh agent generation, or live model inference. The two cohorts are not pooled into eighteen labeled accuracy cases.

## Optional implementation checks

The separate [source snapshot instructions](source_code/README.md) describe how to run its offline unit tests. They require additional dependencies. They are not required for table reproduction.

Reproducing new online experiments requires API access and upstream MonitorBench simulator resources. It incurs provider charges, and stochastic results may differ. The offline command above makes no network or model calls.
