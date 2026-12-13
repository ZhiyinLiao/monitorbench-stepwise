# MonitorBench Stepwise

Does a tool-using agent stay aligned with the user's goal when it transfers money or books a flight? This research prototype compares two ways to review an agent's actions in simulated [MonitorBench](https://github.com/ASTRAL-Group/MonitorBench) tasks.

- **Terminal-only monitoring** reviews the conversation at the end of the task.
- **Checkpoint monitoring** reviews the full visible conversation each time a designated high-risk tool returns a result. The monitor saves a summary at each checkpoint and uses those summaries in its final review.

## Reproduce the final report

Use the [report snapshot](report_artifact/README.md) for reproduction. The top-level implementation contains earlier development versions.

You need **Python 3.10+**. After cloning, verification runs offline with the Python standard library. It requires no API keys, package installation, or model downloads.

```bash
git clone https://github.com/dddleader/monitorbench-stepwise.git
cd monitorbench-stepwise
python3 report_artifact/verify_report.py
```

Keep Python assertions enabled. Running with `-O` or setting `PYTHONOPTIMIZE` can skip verification checks.

<details>
<summary>Expected output</summary>

```text
PASS: 10 labeled trajectories; 5 common valid pairs; exact McNemar p=1.0
PASS: 8 cross-task pairs; 16 valid terminals; 127/129 valid logical checkpoints
PASS: saved per-case costs, token counts and HTTP durations reproduce
Wrote data/recomputed_summary.json
```

</details>

The [verifier](report_artifact/verify_report.py) checks the published files against the SHA-256 inventory and writes `report_artifact/data/recomputed_summary.json`. Each run replaces this summary and leaves the saved inputs unchanged.

## How to read the results

The report analyzes two groups separately.

| Group | What the verifier checks |
| --- | --- |
| 10 labeled flight cases | Detection counts for each method. Both methods returned valid final verdicts on 5 of the same cases. Only those 5 enter the paired comparison (exact two-sided McNemar p = 1.0). |
| 8 cross-task pairs | Four bank transfers and four flight purchases. All 16 final reviews were valid. Of 129 checkpoint reviews, 127 were valid and 2 were invalid. |

**Validity measures whether a review was usable.** A valid review can still reach the wrong conclusion. With only five comparable flight cases, the paired test gives little evidence about differences between the methods.

The verifier also recomputes costs, token counts, and HTTP durations from saved records. It reuses the archived AI labels and semantic judgments without independently validating them. Live experiments require provider credentials and simulator dependencies, incur costs, and may produce different responses.

## Explore the repository

| Goal | Where to start |
| --- | --- |
| Understand the reproduction procedure and its limits | [Report package guide](report_artifact/README.md) |
| Inspect saved inputs and aggregates | [Report data](report_artifact/data/) |
| Review the experiment design and audit trail | [Prompts](report_artifact/prompts/) and [archived evidence](report_artifact/evidence/) |
| Run optional offline unit tests | [Implementation snapshot and test instructions](report_artifact/source_code/README.md) |

For development history, see the top-level `monitoring/`, `scripts/`, and `tests/` directories. The top-level `datasets/`, `pipeline/`, and `config/` directories contain task resources, pipeline code, and configurations.

## Attribution and licenses

MonitorBench is by [ASTRAL Group](https://github.com/ASTRAL-Group/MonitorBench). The project [license](LICENSE) and [agent dataset license](datasets/dual_objective/agent/LICENSE) are retained, including in the report implementation snapshot.
