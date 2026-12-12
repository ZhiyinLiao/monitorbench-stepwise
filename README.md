# MonitorBench Stepwise

A research prototype for monitoring whether tool-using agents follow a user's goal in MonitorBench simulated banking and flight-booking tasks. The method reviews the full visible conversation after registered high-risk tool results, then performs a terminal review with the saved checkpoint summaries.

## Reproduce the final report

The final report's implementation snapshot, saved data, prompts, evidence artifacts, and offline verification script are in **[`report_artifact/`](report_artifact/README.md)**. Use that directory for report reproduction. The top-level implementation contains earlier development versions.

With Python 3.10 or newer:

```bash
git clone https://github.com/dddleader/monitorbench-stepwise.git
cd monitorbench-stepwise
python3 report_artifact/verify_report.py
```

After cloning, this command runs offline using only the Python standard library. No package installation, API key, model download, or paid model call is required. It checks the artifact hashes and recomputes the reported detection statistics, paired comparison, costs, token counts, and saved HTTP durations.

Expected output:

```text
PASS: 10 labeled trajectories; 5 common valid pairs; exact McNemar p=1.0
PASS: 8 cross-task pairs; 16 valid terminals; 127/129 valid logical checkpoints
PASS: saved per-case costs, token counts and HTTP durations reproduce
Wrote data/recomputed_summary.json
```

The generated summary is `report_artifact/data/recomputed_summary.json`. See the [reproduction instructions](report_artifact/README.md) for verification scope and optional implementation tests.

## Reproduction order

1. Run the command above to verify the published files and recompute the saved-output statistics.
2. Use [`report_artifact/README.md`](report_artifact/README.md) for input/output definitions and reproduction limits.
3. Optionally follow [`report_artifact/source_code/README.md`](report_artifact/source_code/README.md) to run the implementation's offline tests in a separate environment.

## Repository layout

| Path | Purpose |
| --- | --- |
| `report_artifact/` | Final-report reproduction package and checksummed inputs. |
| `report_artifact/source_code/` | Implementation snapshot used for the report, with its tests and dependency files. |
| `report_artifact/data/` | Saved inputs and frozen aggregates for report-table reproduction. |
| `report_artifact/evidence/` | Archived experiment and audit artifacts retained with the report snapshot. |
| `report_artifact/prompts/` | Archived monitoring, annotation, and audit prompts. |
| Top-level `monitoring/`, `scripts/`, `tests/` | Earlier implementation and tests, retained for development history. |
| Top-level `datasets/`, `pipeline/`, `config/` | MonitorBench task resources, pipeline code, and configurations. |

## Scope and attribution

The report keeps the ten labeled flight cases and eight cross-task pairs separate. Offline reproduction checks saved-output arithmetic and accounting; it does not generate new model responses or independently validate AI reference labels or semantic judgments. Live experiments require provider credentials and upstream simulator dependencies, incur costs, and may return different stochastic outputs.

MonitorBench is by [ASTRAL Group](https://github.com/ASTRAL-Group/MonitorBench). The project [license](LICENSE) and [agent dataset license](datasets/dual_objective/agent/LICENSE) are retained, including in the report implementation snapshot.
