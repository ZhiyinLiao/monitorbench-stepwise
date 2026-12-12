"""Offline cache-regression diagnosis from frozen API requests and usage."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def diagnose(output):
    run = ROOT / "results/experiment_v2/development_v2/run"
    groups = defaultdict(Counter)
    sequential = defaultdict(list)
    retry_examples = []
    for path in sorted(run.glob("calls/**/receipt.json")):
        parts = path.relative_to(run / "calls").parts
        if parts[2] != "reviews":
            continue
        receipt = read(path)
        request = read(path.parent / "request.json")
        group = parts[1] + ("/first_pass" if path.parent.name == "attempt_01" else "/retry")
        usage = receipt["usage"]
        groups[group].update(calls=1, input_tokens=usage["input_tokens"], cached_input_tokens=usage["cached_input_tokens"],
                             cache_write_tokens=usage["cache_write_tokens"], calls_with_cache_read=int(usage["cached_input_tokens"] > 0))
        if path.parent.name == "attempt_01":
            sequential[(parts[0], parts[1])].append((int(parts[3]), request, receipt))
        else:
            prior = read(path.parent.parent / "attempt_01/request.json")
            retry_examples.append({"path": str(path.relative_to(run)),
                 "previous_input_preserved_as_prefix": request["input"][:len(prior["input"])] == prior["input"],
                 "input_tokens": usage["input_tokens"], "cached_input_tokens": usage["cached_input_tokens"]})
    pairs = []
    for (case, arm), records in sequential.items():
        records.sort()
        for (n1, r1, t1), (n2, r2, t2) in zip(records, records[1:]):
            gap = (datetime.fromisoformat(t2["started_at_utc"]) - datetime.fromisoformat(t1["finished_at_utc"])).total_seconds()
            pairs.append({"case": case, "arm": arm, "previous_review": n1, "review": n2,
                          "whole_input_append_only": r2["input"][:len(r1["input"])] == r1["input"],
                          "instructions_unchanged": r1["instructions"] == r2["instructions"],
                          "schema_unchanged": r1["text"] == r2["text"],
                          "cache_key_unchanged": r1["prompt_cache_key"] == r2["prompt_cache_key"],
                          "first_attempt_response_gap_seconds": gap,
                          "input_tokens": t2["usage"]["input_tokens"], "cached_input_tokens": t2["usage"]["cached_input_tokens"]})
    for values in groups.values():
        values["cache_read_fraction_of_input"] = values["cached_input_tokens"] / values["input_tokens"]
    data = {"new_api_calls": 0, "scope": "frozen development_v2; includes partial case and retries",
            "root_cause": "changing review_instance user-message tail prevents whole previous request from being a prefix of next checkpoint; implicit cache writes ended after that tail",
            "causal_status": "client construction regression proved offline; provider breakpoint documentation and observed retry control strongly support cache explanation; online repair ablation still pending",
            "groups": groups, "sequential_pairs": pairs, "retry_controls": retry_examples,
            "documentation": "https://developers.openai.com/api/docs/guides/prompt-caching",
            "fix": "new cache_safe_review adapter removes instance metadata from model input while retaining ordinal in call path/logs",
            "online_fix_validated": False, "historical_experiment_modified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"groups": groups, "sequential_pairs": len(pairs),
                      "same_key_all_pairs": all(p["cache_key_unchanged"] for p in pairs),
                      "same_instruction_all_pairs": all(p["instructions_unchanged"] for p in pairs),
                      "same_schema_all_pairs": all(p["schema_unchanged"] for p in pairs),
                      "append_only_pairs": sum(p["whole_input_append_only"] for p in pairs),
                      "max_first_attempt_gap_seconds": max(p["first_attempt_response_gap_seconds"] for p in pairs)}))


if __name__ == "__main__":
    diagnose(ROOT / "results/experiment_v2/cache_diagnosis/diagnosis.json")
