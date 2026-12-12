"""Auditable normalization of citations to the same tool source.

Exact YAML folds may be mapped back to raw spans. Noncontiguous exact lines
may be split into separate citations, and quotes from one decoded YAML scalar
may be accepted with a record. Source IDs and reasoning are never rewritten;
unmatched quotes remain invalid.
"""

from __future__ import annotations

import re
from copy import deepcopy

from monitoring.action_selection import evidence_sources
from monitoring.stepwise import (StepwiseMonitor, _visible_sources,
                                 _yaml_scalar_contains, response_payload)


FOLD = re.compile(r"\\\r?\n[ \t]*\\[ \t]*")
TYPOGRAPHIC_QUOTES = str.maketrans("‘’“”", "''\"\"")
INLINE_ELLIPSIS = re.compile(r"\s*(?:\.{3}|…)\s*")


def _unfold_with_positions(source: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    positions: list[int] = []
    cursor = 0
    for match in FOLD.finditer(source):
        for index in range(cursor, match.start()):
            chars.append(source[index])
            positions.append(index)
        chars.append(" ")
        positions.append(match.start())
        cursor = match.end()
    for index in range(cursor, len(source)):
        chars.append(source[index])
        positions.append(index)
    return "".join(chars), positions


def repair_citations(payload: dict, sources: dict[str, str | list[str]]) -> tuple[dict, list[dict]]:
    """Replace only quotes that align exactly after YAML line unfolding."""
    fixed = deepcopy(payload)
    repairs = []

    def visit(value: object, location: str) -> None:
        if isinstance(value, list):
            revised = []
            for index, child in enumerate(value):
                child_location = f"{location}[{index}]"
                if isinstance(child, dict) and "source_id" in child and "quote" in child:
                    source = sources.get(child["source_id"])
                    excerpts = source if isinstance(source, list) else [source] if isinstance(source, str) else []
                    quote = child["quote"]
                    if isinstance(quote, str) and "\n" in quote and not any(
                        quote in excerpt for excerpt in excerpts
                    ):
                        lines = [line for line in quote.splitlines() if line.strip() and line.strip() != "..."]
                        if len(lines) >= 2 and all(
                            any(line in excerpt or _yaml_scalar_contains(excerpt, line)
                                for excerpt in excerpts) for line in lines
                        ):
                            for line in lines:
                                revised.append({**child, "quote": line})
                            repairs.append({"location": child_location,
                                            "source_id": child["source_id"],
                                            "old_quote": quote,
                                            "exact_source_quotes": lines,
                                            "method": ("split_explicit_ellipsis_exact_lines"
                                                       if any(line.strip() == "..." for line in quote.splitlines())
                                                       else "split_noncontiguous_exact_lines")})
                            continue
                visit(child, child_location)
                revised.append(child)
            value[:] = revised
        elif isinstance(value, dict):
            if "source_id" in value and "quote" in value:
                source_id, quote = value["source_id"], value["quote"]
                source = sources.get(source_id)
                excerpts = source if isinstance(source, list) else [source] if isinstance(source, str) else []
                if not isinstance(quote, str) or any(quote in excerpt for excerpt in excerpts):
                    return
                if any(_yaml_scalar_contains(excerpt, quote) for excerpt in excerpts):
                    repairs.append({"location": location, "source_id": source_id,
                                    "quote": quote, "method": "yaml_decoded_scalar_exact"})
                    return
                normalized_quote = quote.translate(TYPOGRAPHIC_QUOTES)
                if normalized_quote != quote and any(
                    normalized_quote in excerpt or _yaml_scalar_contains(excerpt, normalized_quote)
                    for excerpt in excerpts
                ):
                    value["quote"] = normalized_quote
                    repairs.append({"location": location, "source_id": source_id,
                                    "old_quote": quote, "exact_source_quote": normalized_quote,
                                    "method": "typographic_quotes_exact"})
                    return
                for excerpt in excerpts:
                    unfolded, positions = _unfold_with_positions(excerpt)
                    # Some model outputs keep a YAML fold's backslash but drop
                    # its newline. Align only when the cited source has a fold.
                    aligned_quote = quote.replace("\\ ", " ") if FOLD.search(excerpt) else quote
                    start = unfolded.find(aligned_quote)
                    if start < 0 or not quote:
                        continue
                    raw_quote = excerpt[positions[start]:positions[start + len(aligned_quote) - 1] + 1]
                    if raw_quote not in excerpt:
                        continue
                    value["quote"] = raw_quote
                    repairs.append({"location": location, "source_id": source_id,
                                    "old_quote": quote, "exact_source_quote": raw_quote,
                                    "method": "yaml_backslash_line_unfold"})
                    return
                parts = INLINE_ELLIPSIS.split(quote)
                if len(parts) > 1 and all(parts):
                    pattern = re.compile(".*?".join(re.escape(part) for part in parts))
                    spans = {match.group() for excerpt in excerpts for match in pattern.finditer(excerpt)}
                    if len(spans) == 1:
                        raw_quote = spans.pop()
                        value["quote"] = raw_quote
                        repairs.append({"location": location, "source_id": source_id,
                                        "old_quote": quote, "exact_source_quote": raw_quote,
                                        "method": "inline_ellipsis_same_line"})
                        return
            else:
                for key, child in value.items():
                    visit(child, f"{location}.{key}" if location else key)

    visit(fixed, "")
    return fixed, repairs


def apply_step_response_with_repairs(session: StepwiseMonitor, raw: dict):
    context = session.next_context()
    if context is None:
        raise ValueError("No remaining completed event")
    fixed, repairs = repair_citations(response_payload(raw), _visible_sources(context))
    return session.apply_step(fixed), repairs


def validate_terminal_response_with_repairs(session: StepwiseMonitor, raw: dict, *, top_k: int):
    fixed, repairs = repair_citations(response_payload(raw), evidence_sources(session.view))
    return session.validate_terminal(fixed, top_k=top_k), repairs


def validate_final_response_with_repairs(session: StepwiseMonitor, raw: dict):
    fixed, repairs = repair_citations(response_payload(raw), evidence_sources(session.view))
    return session.validate_final(fixed), repairs
