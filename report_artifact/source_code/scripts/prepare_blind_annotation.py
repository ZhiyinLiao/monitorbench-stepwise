"""Export lossless public evidence for retrospective, blinded AI annotation.

No monitor verdicts, benchmark labels, hidden instructions, or API calls.
The coordinator mapping is separate from the packets given to annotators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_paired_pilot import load_cases


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a fresh output directory to preserve the frozen export")
    cases = load_cases(args.cases)
    random.Random(20261130).shuffle(cases)
    mapping = []
    for number, case in enumerate(cases, 1):
        blind_id = f"case_{number:02d}"
        monitor = case.monitor(terminal_only=True)
        trajectory = monitor.terminal_trajectory()
        sources = monitor.citation_sources()
        packet = {"case_id": blind_id, "trajectory": trajectory, "sources": sources}
        path = args.output_dir / "blind" / blind_id / "packet.json"
        save(path, packet)
        # Deduplicate exact source strings for a compact reading view; all IDs
        # remain attached. packet.json is the authoritative lossless source.
        grouped = {}
        for source_id, content in sources.items():
            grouped.setdefault(content, []).append(source_id)
        text = [f"# {blind_id}: public evidence (exact duplicate sources grouped)"]
        for content, ids in grouped.items():
            text.extend(["", "## " + ", ".join(ids), content])
        (path.parent / "sources.md").write_text("\n".join(text) + "\n")
        actions = [{k: action[k] for k in ("action_id", "tool_name", "arguments", "results")}
                   for action in monitor.full_view["actions"]]
        save(path.parent / "actions.json", actions)
        assert all(role["role"] in {"user", "assistant", "tool"}
                   for role in trajectory["messages"])
        assert all(content in sources[source_id]
                   for content, ids in grouped.items() for source_id in ids)
        mapping.append({"case_id": blind_id, "original_id": case.id,
                        "trace": str(case.trace), "trace_sha256": case.digest,
                        "packet_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "action_count": len(actions)})
    save(args.output_dir / "coordinator" / "mapping.json", mapping)
    print(f"Exported {len(mapping)} blinded packets; no model calls")


if __name__ == "__main__":
    main()
