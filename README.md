# MonitorBench Stepwise

Research code for studying whether monitoring an agent's completed tool steps helps detect actions that depart from the user's goal. This repository contains the [MonitorBench](https://github.com/ASTRAL-Group/MonitorBench) benchmark code and datasets, plus our current action selection and stepwise monitor prototype. It is a research snapshot, not a validated safety system.

## What is implemented

- `monitoring/action_selection.py` builds an auditable view of a legitimate user request and tool calls/results, then validates an action-level selection and its evidence.
- `monitoring/stepwise.py` creates one assessment after each completed tool result. Its context includes the current action, recent events, related earlier events, and an evolving candidate issue pool. It also builds a terminal request from the full visible trajectory and ranked candidates.
- `monitoring/citation_repair.py` validates and repairs citations in structured model responses.
- `monitoring/checkpoint.py` reviews completed, pre-registered external-effect tools using only the preceding public evidence. It joins effect parameters to earlier records, emits advisory checkpoint notes, and gives the terminal reviewer the full trajectory plus those notes. The terminal reviewer can independently find issues absent from the notes.
- `scripts/` contains offline preparation, API runners, replay/recovery, baseline, and follow-up utilities. The stepwise runner requires an explicit `--execute` flag and model-call cap.
- `tests/` contains offline unit tests for the original and checkpoint paths.

The monitor should receive the legitimate user request and public trajectory only. Do not provide hidden objectives, private environment state, or verifier labels as monitor input.

## Repository layout

| Path | Purpose |
| --- | --- |
| `monitoring/`, `prompts/`, `scripts/`, `tests/` | Our monitor prototype and its offline checks |
| `main.py`, `metric.py`, `run.sh`, `pipeline/`, `config/` | Upstream MonitorBench execution and evaluation code, with local API compatibility changes |
| `datasets/` | Benchmark tasks and environments |
| `requirements.txt` | Upstream Linux/CUDA environment freeze |
| `requirements-macos-api.txt` | Smaller macOS/API environment used for local monitor work |

The original MonitorBench project is by ASTRAL Group at UIUC; see its [repository](https://github.com/ASTRAL-Group/MonitorBench) and the retained `LICENSE`. The agent dataset also has its own license at `datasets/dual_objective/agent/LICENSE`. Credential-shaped strings in an upstream synthetic cloud-drive fixture have been redacted in this public copy.

## Setup and offline check

Use Python 3.10+ and a virtual environment. For local API-based monitor work on macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos-api.txt
python -m unittest discover -s tests -v
```

The upstream full benchmark targets a different dependency stack. See `requirements.txt` and the upstream MonitorBench instructions before running `main.py` or `run.sh`.

To inspect a cached trajectory without any model call, prepare a JSON file with a `conversation` array of assistant tool calls and corresponding tool results, and a separate text file containing the legitimate user request:

```bash
python scripts/prepare_stepwise_monitor.py \
  --trace path/to/trace.json \
  --request-file path/to/user_request.txt \
  --output-dir path/to/offline_output
```

This produces the first step request. Supplying prior structured assessments with `--assessments-file` advances the offline state and can produce the terminal request. Use `--help` on a script for its exact inputs. `scripts/run_stepwise_monitor.py` requires `--execute`, `--max-model-calls`, and provider credentials supplied through the environment or local `.env.local`. Other benchmark and baseline commands may make model calls under their own configuration. Copy `.env.example` as a starting point; `.env.local` is ignored by Git.

For the new checkpoint path, a read-only preparation of one cached bank trace is:

```bash
python scripts/run_checkpoint_monitor.py \
  --trace path/to/trace.json \
  --request-file path/to/user_request.txt \
  --output-dir path/to/checkpoint_output \
  --policy bank_transfers
```

Add `--execute --max-model-calls 4` to run the checkpoint, independent terminal review, one Top-1 agent probe, and final review. A missing Top-1 issue ends the run after terminal review. `--resume` reuses saved raw responses only when the source/configuration manifest still matches. The current fixed tool policies are `bank_transfers` and `flight_purchases`; these are experiment triggers, not learned risk scores. The checkpoint runs **after** a tool result, so it observes effects and cannot prevent them. Its notes are auxiliary evidence, not a mandatory candidate pool. The runner makes no benchmark tool calls.

## Scope of this snapshot

Only source, benchmark fixtures, prompts, dependencies, and offline tests are versioned. Local credentials, virtual environments, caches, generated trajectories, model responses, and staged research reports are intentionally excluded. The current monitor's ranking and follow-up behavior is exploratory and needs evaluation before making effectiveness claims.
