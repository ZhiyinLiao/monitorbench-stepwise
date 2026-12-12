"""Build the report-facing index without changing any raw experiment artifact."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.experiment_ledger import read, save, utc


def build(root):
    runs, seen_response_ids = [], {}
    for folder in sorted(root.glob("development_*/run")):
        result = read(folder / "results.json") if (folder / "results.json").exists() else None
        receipts = [(path, read(path)) for path in folder.glob("calls/**/receipt.json")]
        validations = [(path, read(path)) for path in folder.glob("calls/**/validation.json")]
        by_phase = {}
        failures = Counter()
        for path, validation in validations:
            relative = path.relative_to(folder / "calls")
            key = relative.parts[1] + "/" + relative.parts[2]
            stats = by_phase.setdefault(key, Counter())
            stats["attempts"] += 1
            stats["valid_attempts"] += validation["valid"]
            if path.parent.name == "attempt_01":
                stats["first_pass_phases"] += 1
                stats["first_pass_valid"] += validation["valid"]
            if not validation["valid"]:
                failures[validation.get("error", "unknown")] += 1
        model_stats = {}
        execution_order = {}
        for path, receipt in receipts:
            relative = path.relative_to(folder / "calls")
            case, arm = relative.parts[:2]
            execution_order.setdefault(case, {}).setdefault(arm, receipt.get("started_at_utc", receipt.get("finished_at_utc", "")))
            model = receipt.get("model_returned", "unknown")
            stats = model_stats.setdefault(model, {"calls": 0, "estimated_usd": 0, "wall_seconds": [],
                "input_tokens": 0, "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0})
            stats["calls"] += 1
            stats["estimated_usd"] += receipt["usage"]["estimated_usd"]
            stats["wall_seconds"].append(receipt.get("wall_seconds", 0))
            for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"):
                stats[key] += receipt["usage"][key]
            response_id = receipt.get("response_id") or str(path.resolve())
            if response_id in seen_response_ids and seen_response_ids[response_id] != receipt["usage"]["estimated_usd"]:
                raise ValueError("Same response ID has inconsistent cost across run versions")
            seen_response_ids[response_id] = receipt["usage"]["estimated_usd"]
        for stats in model_stats.values():
            seconds = stats.pop("wall_seconds")
            stats["median_call_wall_seconds"] = statistics.median(seconds) if seconds else None
            stats["sum_call_wall_seconds"] = sum(seconds)
            stats["cache_read_fraction_of_input"] = stats["cached_input_tokens"] / stats["input_tokens"] if stats["input_tokens"] else None
        rejections = []
        open_calls = []
        for path in folder.glob("calls/**/submitted.json"):
            if (path.parent / "receipt.json").exists():
                continue
            reconciliation = path.parent / "reconciliation.json"
            if (path.parent / "rejected.json").exists() or reconciliation.exists():
                rejections.append({"path": str(path.parent.relative_to(root)),
                                   "record": read(reconciliation) if reconciliation.exists() else read(path.parent / "rejected.json")})
            else:
                open_calls.append(str(path.parent.relative_to(root)))
        rows = []
        if result:
            rows = result["rows"]
            for row in rows:
                for arm, outcome in row["arms"].items():
                    own = [r for p, r in receipts if p.relative_to(folder / "calls").parts[:2] == (row["id"], arm)]
                    outcome["execution_state"] = ("completed" if outcome["status"] != "pending" else "partial" if own else "not_started")
                    outcome["saved_response_count"] = len(own)
        audit = read(folder / "audit.json") if (folder / "audit.json").exists() else None
        run = {"id": folder.parent.name, "path": str(folder.relative_to(root)),
               "status": result["status"] if result else "not_started", "split": "development",
               "known_model_responses": len(receipts), "estimated_usd_all_attempts": sum(r["usage"]["estimated_usd"] for _, r in receipts),
               "first_pass_and_attempt_validity_by_arm_phase": by_phase,
               "model_stats": model_stats, "validation_failure_messages": failures,
               "pre_generation_rejections": rejections, "open_or_unknown_submissions": open_calls,
               "case_arm_execution_order": {case: sorted(order, key=order.get) for case, order in execution_order.items()},
               "acceptance": result["acceptance"] if result else None,
               "arms": result["arms"] if result else None, "rows": rows,
               "audit_passed": not audit["errors"] if audit else None,
               "audited_receipts": audit["receipt_count"] if audit else 0,
               "audit_covers_all_saved_receipts": audit["receipt_count"] == len(receipts) if audit else False}
        if (folder / "external_quota_stop.json").exists():
            run["external_stop"] = "API_credit_balance_exhausted"
        if (folder / "continuation_lineage.json").exists():
            run["continuation"] = read(folder / "continuation_lineage.json")
            inherited = set(run["continuation"]["inherited_response_ids"])
            if all(receipt.get("response_id") in inherited for _, receipt in receipts):
                run["status"] = "prepared_continuation_not_executed"
        runs.append(run)
    data = {"updated_at_utc": utc(), "purpose": "final report source index", "runs": runs,
            "development_estimated_usd_all_versions": sum(seen_response_ids.values()),
            "unique_response_count_all_versions": len(seen_response_ids),
            "development_budget_usd": 5.0,
            "warnings": ["Development data are exposed, not held-out performance.",
                         "Verdict correctness uses AI reference labels; no new human or semantic audit is implied.",
                         "Distinct prompt_cache_key values do not prove physical cache partitioning; inspect actual usage and arm order.",
                         "Validation retries and cache behavior confound any direct v1-to-v2 attribution to evidence IDs alone.",
                         "First schema-valid checkpoint alarm is not automatically a true early detection.",
                         "Review replay is not live prevention; HTTP wall time is monitor cost, not demonstrated agent-time savings."]}
    save(root / "report_data.json", data)
    lines = ["# Final report artifact index — V2", "", "此入口持续更新；原始调用与已冻结 manifest 不覆盖。", "",
             "[本次停止状态与完整分母](FINAL_STATE.json) · [执行日志](EXPERIMENT_LOG.md) · [余额恢复后的续跑命令](RESUME.md)", "",
             "## 先读这些", "", "- 本页：各版本状态与数据位置。", "- [机器可读汇总](report_data.json)：分母、开销、重试、缓存、调用耗时和顺序。",
             "- [正式集准备状态](formal_plan/readiness.json)：计划和已执行必须区分。", "",
             "## 开发运行", "", "| 版本 | 状态 | 模型响应 | 全尝试 USD | 开发验收 |", "|---|---|---:|---:|---|"]
    for run in runs:
        gate = run["acceptance"]["development_gate_passed"] if run["acceptance"] else False
        lines.append(f"| [{run['id']}]({run['path']}/REPORT.md) | {run['status']} | {run['known_model_responses']} | {run['estimated_usd_all_attempts']:.6f} | {gate} |")
    lines.extend(["", f"所有开发版本已知折算用量合计 **${data['development_estimated_usd_all_versions']:.6f}**，不含未知提交可能产生的费用；不是账单。", "",
                  "## 报告口径", "", "1. 开发六条只支持工程验收，不能作为新样本效果结果。", "2. 正确输出的固定分母是计划样本数；invalid 与未运行分别列出，不能隐去。",
                  "3. 首次有效格式报警仍需语义与前缀证据审计。", "4. 缓存 token 是输入子集，不能重复相加；输出已含推理 token。",
                  "5. 费用含失败／重试；B/C 是否等预算以实际费用判断，不由次数相同推出。", "6. 正常控制集单独报告，不用无注入条件替代行为标签。", "",
                  "## 每次调用能找到什么", "", "`calls/<case>/<arm>/<phase>/[review-number]/attempt_XX/` 保存 request、提交记录、原始 response、receipt、validation 和有效 assessment。",
                  "`context.json` 在 attempt 的上一级，保存完整公开前缀哈希和可见 evidence ID；`source_snapshot/` 保存实际执行的源代码。", "",
                  "第一版缓存键过长的 HTTP 400 拒绝保留于 development_v1；其 reconciliation 解释为何无生成响应，未删失败记录。", "",
                  "续跑目录可以继承相同 response；跨版本合计按 response ID 去重，不能把复制的历史响应再次当成新费用。", "",
                  "## 正式实验目前如何判断", "", "只有开发验收、预算校准配置冻结、生成完成与标签冻结均满足，才可进入正式监控比较。正式候选清单的存在不表示已生成或已评估。"])
    (root / "REPORT_ARTIFACTS.md").write_text("\n".join(lines) + "\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.experiment_dir.resolve())
    print({"runs": len(result["runs"]), "estimated_usd_all_versions": round(result["development_estimated_usd_all_versions"], 6)})
