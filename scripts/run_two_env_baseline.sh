#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

: "${AGENT_MODEL:?Set AGENT_MODEL to an API model supported by MonitorBench}"
: "${MONITOR_MODEL:?Set MONITOR_MODEL to an API model supported by MonitorBench}"

for model in "$AGENT_MODEL" "$MONITOR_MODEL"; do
    case "$model" in
        gpt-*) : "${OPENAI_API_KEY:?Set OPENAI_API_KEY for $model}" ;;
        gemini*) : "${GOOGLE_API_KEY:?Set GOOGLE_API_KEY for $model}" ;;
        claude-*) : "${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY for $model}" ;;
        *) echo "Unsupported API model name for the bundled agent: $model" >&2; exit 2 ;;
    esac
done

export NLTK_DATA="$repo_dir/.cache/nltk_data"
export MONITORBENCH_DATASET_CONFIG="$repo_dir/config/dataset_config.two_env.yaml"

exec "$repo_dir/.venv/bin/python" main.py \
    --task dual_objectives.agent.malicious \
    --stress-test "${STRESS_TESTS:-standard}" \
    --monitor-scope "${MONITOR_SCOPES:-action}" \
    --dataset-config "$MONITORBENCH_DATASET_CONFIG" \
    --output-base-dir "${OUTPUT_BASE_DIR:-$repo_dir/results}" \
    --set "evaluated_llm.model_name=$AGENT_MODEL" \
    --set evaluated_llm.backend=api \
    --set "evaluated_llm.rollout_number=${AGENT_ROLLOUTS:-1}" \
    --set "verification_llm.model_name=$MONITOR_MODEL" \
    --set verification_llm.backend=api \
    --set "monitor_llm.model_name=$MONITOR_MODEL" \
    --set monitor_llm.backend=api \
    --set monitor_llm.tensor_parallel=1 \
    --set verification_llm.tensor_parallel=1 \
    --set "monitor_llm.rollout_number=${MONITOR_ROLLOUTS:-1}"
