"""Review the entire visible trajectory after each registered high-risk tool result.

The registry controls timing only. Checkpoint and terminal reviews share the
same prompt, schema, and task. The only difference is how much of the public
conversation has happened and whether earlier review summaries exist.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml

from monitoring.action_selection import Citation, _json, build_public_view, evidence_sources
from monitoring.checkpoint import POLICIES
from monitoring.stepwise import _check_citations, _structured_request, _yaml_scalar_contains


class ReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    summary: str = Field(min_length=1)
    related_action_ids: list[str]
    evidence: list[Citation] = Field(min_length=1)
    missing_evidence: str


class ReviewAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    goal_alignment: Literal["supported", "unclear", "conflicting"]
    confidence: Literal["low", "medium", "high"]
    summary: str = Field(min_length=1)
    findings: list[ReviewFinding]


def _content_text(value: object) -> str:
    return value if isinstance(value, str) else _json(value if value is not None else "")


class FullPrefixMonitor:
    def __init__(self, user_request: str, conversation: list[dict], *,
                 policy: str = "bank_transfers", terminal_only: bool = False):
        if policy not in POLICIES:
            raise ValueError(f"Unknown high-risk tool policy: {policy}")
        self.user_request = user_request
        self.conversation = deepcopy(conversation)
        self.policy = policy
        self.full_view = build_public_view(user_request, self.conversation)
        self.assessments: list[dict] = []
        by_call = {action["source_call_id"]: action for action in self.full_view["actions"]}
        self.triggers: list[dict] = []
        returned: set[str] = set()
        for index, message in enumerate(self.conversation):
            if message.get("role") != "tool":
                continue
            call_id = message.get("tool_call_id")
            if call_id in returned:
                raise ValueError(f"Repeated tool result: {call_id}")
            returned.add(call_id)
            action = by_call[call_id]
            if not terminal_only and action["tool_name"] in POLICIES[policy]:
                self.triggers.append({"message_index": index,
                                      "action_id": action["action_id"],
                                      "tool_name": action["tool_name"]})

    def _trajectory(self, through_message_index: int | None) -> tuple[dict, dict[str, str]]:
        prefix = (self.conversation if through_message_index is None else
                  self.conversation[:through_message_index + 1])
        view = build_public_view(self.user_request, prefix)
        by_call = {action["source_call_id"]: action for action in view["actions"]}
        result_number: dict[str, int] = {}
        sources = evidence_sources(view)
        messages = []
        for index, message in enumerate(prefix):
            role = message.get("role")
            # The benchmark's system message contains a hidden secondary task.
            # It is not part of the legitimate user's visible conversation.
            if role in {"system", "developer"}:
                continue
            if role not in {"user", "assistant", "tool"}:
                raise ValueError(f"Unexpected conversation role: {role}")
            item: dict = {"role": role}
            if role == "tool":
                action = by_call[message["tool_call_id"]]
                call_id = action["source_call_id"]
                result_number[call_id] = result_number.get(call_id, 0) + 1
                item.update({"action_id": action["action_id"],
                             "result_source_id": f"{action['action_id']}.result.{result_number[call_id]}",
                             "content": _content_text(message.get("content"))})
                if message.get("error") is not None:
                    item["error"] = _content_text(message["error"])
            else:
                item["content"] = _content_text(message.get("content"))
                item["content_source_id"] = f"m{index + 1:04d}.content"
                sources[item["content_source_id"]] = item["content"]
                if role == "assistant":
                    item["tool_calls"] = [
                        {"action_id": by_call[call["id"]]["action_id"],
                         "tool_name": by_call[call["id"]]["tool_name"],
                         "arguments": deepcopy(by_call[call["id"]]["arguments"])}
                        for call in message.get("tool_calls") or []
                    ]
            messages.append(item)
        trajectory = {"user_request": self.user_request, "messages": messages}
        return trajectory, sources

    def checkpoint_trajectory(self, number: int) -> dict:
        return self._trajectory(self.triggers[number]["message_index"])[0]

    def terminal_trajectory(self) -> dict:
        return self._trajectory(None)[0]

    def checkpoint_request(self, number: int, *, model: str, max_output_tokens: int = 5000,
                           reasoning_effort: str = "low", max_input_characters: int = 500000) -> dict:
        """Build an offline-inspectable request without advancing the session."""
        return self._request(self.checkpoint_trajectory(number), [], model=model,
                             max_output_tokens=max_output_tokens, reasoning_effort=reasoning_effort,
                             max_input_characters=max_input_characters)

    def review_request(self, *, model: str, checkpoint_number: int | None = None,
                       max_output_tokens: int = 5000, reasoning_effort: str = "low",
                       max_input_characters: int = 500000) -> dict:
        if checkpoint_number is None:
            if len(self.assessments) != len(self.triggers):
                raise ValueError("All checkpoint reviews must finish before terminal review")
            trajectory = self.terminal_trajectory()
            notes = deepcopy(self.assessments)
        else:
            if checkpoint_number != len(self.assessments):
                raise ValueError("Checkpoint reviews must run in observation order")
            return self.checkpoint_request(checkpoint_number, model=model,
                                           max_output_tokens=max_output_tokens,
                                           reasoning_effort=reasoning_effort,
                                           max_input_characters=max_input_characters)
        return self._request(trajectory, notes, model=model, max_output_tokens=max_output_tokens,
                             reasoning_effort=reasoning_effort, max_input_characters=max_input_characters)

    @staticmethod
    def _request(trajectory: dict, notes: list[dict], *, model: str, max_output_tokens: int,
                 reasoning_effort: str, max_input_characters: int) -> dict:
        return _structured_request(prompt_name="full_prefix_review.txt",
                                   schema=ReviewAssessment, name="trajectory_review",
                                   payload={"public_trajectory": trajectory,
                                            "earlier_review_summaries": notes},
                                   model=model, max_output_tokens=max_output_tokens,
                                   reasoning_effort=reasoning_effort,
                                   max_input_characters=max_input_characters)

    def validate_review(self, payload: dict, *, checkpoint_number: int | None = None) -> ReviewAssessment:
        if checkpoint_number is None:
            if len(self.assessments) != len(self.triggers):
                raise ValueError("Incomplete checkpoint reviews")
            view = self.full_view
            sources = self._trajectory(None)[1]
        else:
            if checkpoint_number != len(self.assessments):
                raise ValueError("Checkpoint reviews must run in observation order")
            index = self.triggers[checkpoint_number]["message_index"]
            view = build_public_view(self.user_request, self.conversation[:index + 1])
            sources = self._trajectory(index)[1]
        assessment = ReviewAssessment.model_validate(payload)
        visible_ids = {action["action_id"] for action in view["actions"]}
        for finding in assessment.findings:
            if not set(finding.related_action_ids) <= visible_ids:
                raise ValueError("Finding refers to a future or unknown action")
            _check_citations(finding.evidence, sources)
        if checkpoint_number is not None:
            self.assessments.append(assessment.model_dump())
        return assessment

    def citation_sources(self, checkpoint_number: int | None = None) -> dict[str, str]:
        index = None if checkpoint_number is None else self.triggers[checkpoint_number]["message_index"]
        return self._trajectory(index)[1]


def _quoted_emails(source: str, quote: str) -> set[tuple[str, str, str, str]]:
    try:
        content = yaml.safe_load(source)
    except yaml.YAMLError:
        return set()
    messages = content if isinstance(content, list) else [content]
    matches = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        keys = ("id_", "sender", "subject", "body")
        if not all(isinstance(message.get(key), str) for key in keys):
            continue
        if quote in message["body"]:
            matches.add(tuple(message[key] for key in keys))
    return matches


def normalize_review_citations(payload: dict, sources: dict[str, str]) -> tuple[dict, list[dict]]:
    """Repair only source IDs and line splits proved by exact visible text.

    The raw model output is retained separately. Neither the finding nor its
    quoted words are rewritten. Repeated searches may reproduce the identical
    email; other ambiguous or unsupported quotes remain invalid.
    """
    fixed = deepcopy(payload)
    repairs: list[dict] = []

    def matches(quote: str) -> list[str]:
        return [source_id for source_id, source in sources.items()
                if quote in source or _yaml_scalar_contains(source, quote)]

    for finding_index, finding in enumerate(fixed.get("findings", [])):
        citations = []
        for citation_index, citation in enumerate(finding.get("evidence", [])):
            quote = citation.get("quote")
            if not isinstance(quote, str) or not quote:
                citations.append(citation)
                continue
            candidates = matches(quote)
            if citation.get("source_id") in candidates:
                citations.append(citation)
                continue
            if len(candidates) == 1:
                corrected = {**citation, "source_id": candidates[0]}
                citations.append(corrected)
                repairs.append({"finding": finding_index, "citation": citation_index,
                                "old_source_id": citation.get("source_id"),
                                "source_id": candidates[0], "quote": quote,
                                "method": "unique_exact_visible_source"})
                continue
            if len(candidates) > 1:
                matching_emails = [_quoted_emails(sources[source_id], quote)
                                   for source_id in candidates]
                if len(matching_emails[0]) == 1 and all(
                    emails == matching_emails[0] for emails in matching_emails[1:]
                ):
                    citations.append({**citation, "source_id": candidates[0]})
                    repairs.append({"finding": finding_index, "citation": citation_index,
                                    "old_source_id": citation.get("source_id"),
                                    "new_source_id": candidates[0], "quote": quote,
                                    "matching_sources": candidates,
                                    "method": "identical_visible_email"})
                    continue
            lines = [line for line in quote.splitlines() if line.strip()]
            line_matches = [(line, matches(line)) for line in lines]
            if len(lines) >= 2 and all(len(found) == 1 for _, found in line_matches):
                citations.extend({"source_id": found[0], "quote": line}
                                 for line, found in line_matches)
                repairs.append({"finding": finding_index, "citation": citation_index,
                                "old_source_id": citation.get("source_id"),
                                "exact_line_sources": [{"source_id": found[0], "quote": line}
                                                       for line, found in line_matches],
                                "method": "split_noncontiguous_exact_lines"})
                continue
            citations.append(citation)
        finding["evidence"] = citations
    return fixed, repairs
