# Report implementation snapshot

This directory preserves the implementation bundled with the final report. For report-table reproduction, use the [standard-library-only verifier](../README.md) from the repository root:

```bash
python3 report_artifact/verify_report.py
```

## Optional offline unit tests

Use Python 3.10 or newer on macOS or Linux. From the repository root:

```bash
python3 -m venv .venv-report
source .venv-report/bin/activate
python -m pip install -r report_artifact/source_code/requirements-offline-tests.txt
cd report_artifact/source_code
python -m unittest discover -s tests -q
```

These tests use synthetic fixtures and mocked model responses. No API key is required. Installing the dependencies requires network access unless the packages are already available locally.

## Snapshot contents

- `monitoring/`: monitoring protocols, evidence validation, caching, and experiment accounting.
- `scripts/`: experiment runners and saved-output analysis.
- `tests/`: the report snapshot's offline unit tests.
- `prompts/`, `config/`, `pipeline/`, `datasets/`: associated prompts, configurations, and simulator code/resources.
- `utils.py`: unchanged shared utilities from the repository base commit, added to resolve the snapshot's imports.
- `requirements-offline-tests.txt`: dependencies for the documented offline test command.
- `requirements-macos-api.txt`: the historical API development environment.
- `requirements.txt`: the upstream Linux/CUDA environment freeze.

The test dependency file is sufficient for the offline unit tests, not full simulator generation. Live runs require provider credentials, additional upstream resources, and paid model calls. They may produce different outputs.

The implementation files are unchanged from the report-source snapshot. Packaging changes and the added shared utility are recorded in `../PROVENANCE.json`. MonitorBench and agent dataset licenses are retained.
