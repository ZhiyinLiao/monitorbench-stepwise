"""One small live DeepSeek Responses API connectivity check; requires --execute."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.deepseek_api import DEFAULT_ENV_FILE, create_client, require_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("No API call made; add --execute for the live check")
    require_model(args.model)
    with create_client(env_file=args.env_file) as client:
        response = client.responses.create(
            model=args.model, instructions="Reply with a JSON object containing status: ok.",
            input="Connectivity and structured output check",
            reasoning={"effort": "none"}, max_output_tokens=64,
            text={"format": {"type": "json_schema", "name": "connectivity_check",
                             "schema": {"type": "object", "properties": {
                                 "status": {"type": "string", "enum": ["ok"]}},
                                 "required": ["status"], "additionalProperties": False}}})
    if response.status != "completed" or not response.output_text.strip():
        raise RuntimeError(f"DeepSeek response was {response.status} or had no text")
    payload = json.loads(response.output_text)
    if payload != {"status": "ok"}:
        raise RuntimeError("DeepSeek structured response did not match the expected schema")
    print(f"DeepSeek Responses API OK: model={response.model}, structured_output=ok")


if __name__ == "__main__":
    main()
