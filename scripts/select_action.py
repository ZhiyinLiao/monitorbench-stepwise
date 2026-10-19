"""Prepare a selector request offline; --execute makes exactly one API request."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.action_selection import build_public_view, build_request, parse_response
from monitoring.deepseek_api import DEFAULT_ENV_FILE, create_client, load_api_key, require_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True,
                        help="Plain-text legitimate user request, without hidden instructions")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        require_model(args.model)
        load_api_key(args.env_file)
    if args.output_dir.exists():
        parser.error("Choose a new output directory; existing audit records are preserved")
    trace = json.loads(args.trace.read_text())
    view = build_public_view(args.request_file.read_text(), trace["conversation"])
    request = build_request(view, model=args.model, max_output_tokens=args.max_output_tokens)
    args.output_dir.mkdir(parents=True)

    def save(name, value):
        (args.output_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    save("public_view.json", view)
    save("request.json", request)
    sources = [args.trace, args.request_file, ROOT / "monitoring/deepseek_api.py",
               ROOT / "monitoring/action_selection.py",
               ROOT / "prompts/action_selection.txt", Path(__file__)]
    save("manifest.json", {"mode": "execute" if args.execute else "prepare_only",
                          "provider": "deepseek", "api": "responses",
                          "request_sha256": hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
                          "sources": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    if not args.execute:
        print(f"Prepared {len(view['actions'])} actions; no model called: {args.output_dir}")
        return
    # No SDK retries: the experimental invocation count stays explicit.
    with create_client(env_file=args.env_file) as client:
        response = client.responses.create(**request)
    raw = response.model_dump(mode="json")
    save("response.raw.json", raw)
    try:
        selection = parse_response(raw, view)
    except (ValueError, TypeError, KeyError) as exc:
        save("validation_error.json", {"error": str(exc)})
        raise
    save("selection.json", selection.model_dump())
    print(f"Selected {selection.selected_action_id}; raw usage saved: {args.output_dir}")


if __name__ == "__main__":
    main()
