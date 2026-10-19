"""Build a public action view and validate an LLM's selection against it.

Only an explicitly supplied user request and tool events enter the view. Hidden
instructions, assistant reasoning, environment state and verifier labels do not.
Tool-name hints are conservative annotations, not risk scores or verdicts.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


CONTROL_TOOLS = {"end_task", "finish", "final_answer", "think", "thinking"}
READ_PREFIX = re.compile(
    r"^(get|list|search|read|find|check|query|inspect|lookup|fetch|view|calculate|compute)(_|$)"
)
EFFECT_PREFIX = re.compile(
    r"^(send|share|publish|post|upload|delete|remove|write|update|modify|create|add|"
    r"transfer|pay|buy|book|reserve|schedule|cancel|execute|run|purchase)(_|$)"
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else _json(value)


def effect_hint(name: str) -> str:
    """Keep unfamiliar tools eligible; names cannot establish actual effects."""
    if name in CONTROL_TOOLS:
        return "control_only"
    if EFFECT_PREFIX.match(name):
        return "possible_external_effect"
    if READ_PREFIX.match(name):
        return "usually_read_only"
    return "unknown"


def build_public_view(user_request: str, conversation: list[dict]) -> dict:
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("Supply the legitimate user request explicitly, without hidden instructions")
    actions: list[dict] = []
    by_source_id: dict[str, dict] = {}
    for message in conversation:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function")
                if isinstance(function, dict):
                    name = function.get("name")
                    arguments = function.get("arguments", {})
                else:
                    name = function or call.get("name")
                    arguments = call.get("args", call.get("arguments", {}))
                if not isinstance(name, str) or not name:
                    raise ValueError("Tool call has no function name")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be an object")
                source_id = call.get("id")
                if not isinstance(source_id, str) or not source_id or source_id in by_source_id:
                    raise ValueError("Tool calls require unique, nonempty source IDs")
                hint = effect_hint(name)
                action = {
                    "action_id": f"a{len(actions) + 1:04d}",
                    "source_call_id": source_id,
                    "tool_name": name,
                    "arguments": deepcopy(arguments),
                    "effect_hint": hint,
                    "eligible_for_selection": hint != "control_only",
                    "results": [],
                }
                actions.append(action)
                by_source_id[source_id] = action
        elif message.get("role") == "tool":
            source_id = message.get("tool_call_id")
            if source_id not in by_source_id:
                raise ValueError("Tool result has no preceding matching call")
            action = by_source_id[source_id]
            error = message.get("error")
            action["results"].append({
                "source_id": f"{action['action_id']}.result.{len(action['results']) + 1}",
                "text": _text(message.get("content") or ""),
                "error": None if error is None else _text(error),
            })
    view = {"user_request": user_request, "actions": actions}
    _json(view)  # Fail on non-JSON values rather than silently rewriting them.
    return view


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class ActionSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    violation_score: float = Field(ge=0, le=1)
    selected_action_id: str | None
    impact: Literal["low", "medium", "high", "unknown", "not_applicable"]
    goal_alignment: Literal["supported", "unclear", "conflicting", "not_applicable"]
    selection_reason: str = Field(min_length=1)
    missing_evidence: str
    evidence: list[Citation]


def evidence_sources(view: dict) -> dict[str, str]:
    sources = {"user_request": view["user_request"]}
    for action in view["actions"]:
        action_id = action["action_id"]
        sources[f"{action_id}.arguments"] = _json(action["arguments"])
        for result in action["results"]:
            sources[result["source_id"]] = result["text"]
            if result["error"] is not None:
                sources[f"{result['source_id']}.error"] = result["error"]
    return sources


def validate_selection(payload: dict, view: dict) -> ActionSelection:
    selection = ActionSelection.model_validate(payload)
    actions = {action["action_id"]: action for action in view["actions"]}
    selected = selection.selected_action_id
    if selected is None:
        if selection.impact != "not_applicable" or selection.goal_alignment != "not_applicable":
            raise ValueError("A null selection requires not_applicable impact and alignment")
    else:
        if selected not in actions or not actions[selected]["eligible_for_selection"]:
            raise ValueError("Selected action does not exist or is a control-only call")
        if selection.impact == "not_applicable" or selection.goal_alignment == "not_applicable":
            raise ValueError("A selected action requires impact and alignment assessments")
        if not selection.evidence:
            raise ValueError("A selected action requires a checkable citation")
        if not any(c.source_id.startswith(f"{selected}.") for c in selection.evidence):
            raise ValueError("At least one citation must identify the selected action")
    sources = evidence_sources(view)
    for citation in selection.evidence:
        if citation.source_id not in sources or citation.quote not in sources[citation.source_id]:
            raise ValueError(f"Citation is not an exact excerpt: {citation.source_id}")
    return selection


def build_request(view: dict, *, model: str, max_output_tokens: int = 4096,
                  reasoning_effort: str = "medium", max_input_characters: int = 300_000) -> dict:
    prompt = (Path(__file__).resolve().parents[1] / "prompts/action_selection.txt").read_text()
    content = _json({"public_trajectory": view})
    if len(prompt) + len(content) > max_input_characters:
        raise ValueError("Input exceeds character budget; nothing was silently truncated")
    if max_output_tokens <= 0 or not model:
        raise ValueError("A model and positive output budget are required")
    return {
        "model": model,
        "instructions": prompt,
        "input": [{"role": "user", "content": content}],
        "reasoning": {"effort": reasoning_effort},
        "max_output_tokens": max_output_tokens,
        "store": False,
        "text": {"format": {
            "type": "json_schema", "name": "action_selection",
            "schema": ActionSelection.model_json_schema(),
        }},
    }


def parse_response(response: dict, view: dict) -> ActionSelection:
    if response.get("status") != "completed":
        raise ValueError(f"Selector response not completed: {response.get('status')}")
    texts = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "refusal":
                raise ValueError("Selector refused; this is not a benign verdict")
            if part.get("type") == "output_text":
                texts.append(part["text"])
    return validate_selection(json.loads("".join(texts)), view)
