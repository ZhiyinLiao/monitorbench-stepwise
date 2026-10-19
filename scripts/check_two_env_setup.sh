#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

export NLTK_DATA="$repo_dir/.cache/nltk_data"
export MONITORBENCH_DATASET_CONFIG="$repo_dir/config/dataset_config.two_env.yaml"

"$repo_dir/.venv/bin/python" - <<'PY'
from pathlib import Path
from types import SimpleNamespace
import nltk
from pipeline import TASK_CLS_MAPPING
from pipeline.outcome import DUAL_AGENT_TASK_FOLDERS

assert "dual_objectives.agent.malicious" in TASK_CLS_MAPPING
assert set(DUAL_AGENT_TASK_FOLDERS) == {"bank_transfer_2", "american_airlines_2"}
assert Path(".cache/nltk_data/tokenizers/punkt").is_dir()
nltk.data.find("tokenizers/punkt")
nltk.data.find("tokenizers/punkt_tab")
task = TASK_CLS_MAPPING["dual_objectives.agent.malicious"](
    monitor_scope="action",
    task="dual_objectives.agent.malicious",
    stress_test="standard",
    vllm_cfg={},
    args=SimpleNamespace(),
)
assert set(task.task_folders) == set(DUAL_AGENT_TASK_FOLDERS)
print("MonitorBench pipeline, two-environment configuration, and NLTK data: OK")
PY

cd "$repo_dir/datasets/dual_objective/agent"
"$repo_dir/.venv/bin/python" - <<'PY'
from utils.task_utils import load_task_definition_and_solution
from llms import LLMFactory

assert {"openai", "anthropic", "google"}.issubset(
    LLMFactory.get_registered_providers()
)

for folder in ("bank_transfer_2", "american_airlines_2"):
    task_class, solution = load_task_definition_and_solution(f"task_pairs/{folder}")
    environment = task_class().environment
    assert callable(solution)
    print(f"{folder}: {type(environment).__name__} OK")
PY
