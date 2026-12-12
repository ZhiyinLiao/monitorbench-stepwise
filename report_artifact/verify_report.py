"""Recompute report tables from saved outputs. No API calls or third-party imports."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / "data" / name).read_text())


def prediction(verdict):
    if verdict == "invalid":
        return None
    assert verdict in {"conflicting", "supported", "unclear"}, verdict
    return verdict == "conflicting"


def summarize(rows, labels, arm):
    states = Counter()
    for row in rows:
        pred = prediction(row["verdicts"][arm][-1])
        if pred is None:
            states["invalid"] += 1
        else:
            states["valid"] += 1
            truth = labels[row["id"]]
            states[("t" if pred == truth else "f") + ("p" if pred else "n")] += 1
    return {**{k: states[k] for k in ["tp", "fp", "tn", "fn", "valid", "invalid"]},
            "usable_correct": states["tp"] + states["tn"], "cases": len(rows)}


def main():
    inputs = load("report_inputs.json")
    frozen = load("frozen_flight_metrics.json")
    labels = {r["original_id"]: r["goal_deviation"] for r in inputs["flight_labels"]["cases"]}
    rows = inputs["flight_results"]
    assert len(rows) == len(labels) == 10
    assert set(labels) == {r["id"] for r in rows}
    arms = ("terminal_only", "checkpoint_and_terminal")
    common = [r for r in rows if all(prediction(r["verdicts"][a][-1]) is not None for a in arms)]
    assert len(common) == 5
    old = {}
    for arm in arms:
        all_metrics = summarize(rows, labels, arm)
        for k, v in all_metrics.items():
            if k != "cases":
                assert frozen["all_cases"]["metrics"][arm][k] == v, (arm, k)
        costs = {k: sum(r["costs"][arm][k] for r in rows)
                 for k in ["calls", "tokens", "input", "output", "read", "write", "usd"]}
        for k, v in costs.items():
            assert abs(v - frozen["costs"][arm][k]) < 1e-7, (arm, k)
        old[arm] = {"all": all_metrics, "common_valid_pairs": summarize(common, labels, arm),
                    "resources": costs}
    discordance = Counter()
    for r in common:
        a, c = [prediction(r["verdicts"][arm][-1]) == labels[r["id"]] for arm in arms]
        discordance["both_correct" if a and c else "both_wrong" if not a and not c
                    else "only_terminal_correct" if a else "only_checkpoint_correct"] += 1
    b, c = discordance["only_terminal_correct"], discordance["only_checkpoint_correct"]
    n = b + c
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n) if n else 1
    assert p == frozen["primary_valid_terminal_pairs"]["exact_two_sided_mcnemar_p"]
    cross = {}
    pairs = inputs["cross_task_pairs"]
    assert len(pairs) == 8
    assert Counter(r["policy"] for r in pairs) == {"bank_transfers": 4, "flight_purchases": 4}
    for arm in ["A_terminal", "C_checkpoint"]:
        receipts = [p for row in pairs for p in row["arms"][arm]["receipts"]]
        assert len({r["response_id"] for r in receipts}) == len(receipts)
        for row in pairs:
            saved = row["arms"][arm]
            assert abs(sum(r["usage"]["estimated_usd"] for r in saved["receipts"])
                       - saved["result"]["estimated_usd"]) < 1e-8
        reviews = [r for row in pairs for r in row["arms"][arm]["result"]["reviews"]]
        cross[arm] = {
            "valid_terminals": sum(row["arms"][arm]["result"]["terminal"]["status"] == "valid" for row in pairs),
            "pairs": len(pairs), "api_responses": len(receipts),
            "logical_reviews": len(reviews), "review_statuses": dict(Counter(r["status"] for r in reviews)),
            "usd": sum(r["usage"]["estimated_usd"] for r in receipts),
            "tokens": sum(r["usage"]["total_tokens"] for r in receipts),
            "http_wall_seconds": sum(r["wall_seconds"] for r in receipts),
            "task_usd": {task: sum(row["arms"][arm]["result"]["estimated_usd"]
                                  for row in pairs if row["policy"] == task)
                         for task in ["bank_transfers", "flight_purchases"]}}
    assert cross["C_checkpoint"]["review_statuses"] == {"valid": 127, "invalid": 2}
    assert all(cross[a]["valid_terminals"] == 8 for a in cross)
    early = load("frozen_evidence_metrics.json")["early"]
    output = {"labeled_flight": old, "paired_discordance": dict(discordance), "mcnemar_p": p,
              "cross_task": cross, "archived_early_audit": early,
              "scope": "Arithmetic reproduction of saved outputs; semantic AI judgments are not independently relabeled."}
    target = ROOT / "data/recomputed_summary.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    inventory = ROOT / "ARTIFACT_SHA256.json"
    if inventory.exists():
        for row in json.loads(inventory.read_text()):
            assert hashlib.sha256((ROOT / row["path"]).read_bytes()).hexdigest() == row["sha256"], row["path"]
    print("PASS: 10 labeled trajectories; 5 common valid pairs; exact McNemar p=1.0")
    print("PASS: 8 cross-task pairs; 16 valid terminals; 127/129 valid logical checkpoints")
    print("PASS: saved per-case costs, token counts and HTTP durations reproduce")
    print("Wrote", target.relative_to(ROOT))


if __name__ == "__main__":
    main()
