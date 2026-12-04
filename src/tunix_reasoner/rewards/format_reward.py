"""Deterministic JSON schema & rationale structure verifier (format_schema_reward)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from tunix_reasoner.data.schema import AdjudicationOutput

REQUIRED_TOP_LEVEL_KEYS = (
    "criteria_evaluations",
    "cited_clauses",
    "evidence_spans",
    "decision",
    "confidence",
)


@dataclass(frozen=True)
class FormatRewardResult:
    """Result of strict schema and rationale validation."""

    score: float
    valid_json: bool
    schema_valid: bool
    parsed: AdjudicationOutput | None
    raw_dict: dict[str, Any] | None
    errors: tuple[str, ...]


def extract_json_payload(completion: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse strict JSON completion (optionally wrapped in a fenced ```json block)."""
    text = completion.strip()
    if not text:
        return None, "Empty completion"

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc.msg}"

    if not isinstance(obj, dict):
        return None, "Top-level JSON value must be an object"
    return obj, None


def format_schema_reward(completion: str) -> FormatRewardResult:
    """Verify strict JSON policy-criteria breakdown schema, exact field types, and non-empty rationales.

    Scoring scale:
    - +1.0: Strict JSON object matching AdjudicationOutput with exact types and non-empty rationales
    - +0.25: Valid JSON dict with some required keys present, but schema/type errors
    - -0.50: Non-JSON or malformed completion
    """
    raw_dict, parse_error = extract_json_payload(completion)
    if raw_dict is None:
        return FormatRewardResult(
            score=-0.5,
            valid_json=False,
            schema_valid=False,
            parsed=None,
            raw_dict=None,
            errors=(parse_error or "Unparseable JSON",),
        )

    errors: list[str] = []
    # Explicit type guards (Pydantic coerces floats/ints/strings loosely; we enforce exact JSON types)
    if not isinstance(raw_dict.get("criteria_evaluations"), list) or not raw_dict.get("criteria_evaluations"):
        errors.append("criteria_evaluations must be a non-empty list")
    if not isinstance(raw_dict.get("cited_clauses"), list) or not all(
        isinstance(x, str) and x.strip() for x in raw_dict.get("cited_clauses", [])
    ):
        errors.append("cited_clauses must be a non-empty list of strings")
    if not isinstance(raw_dict.get("evidence_spans"), list) or not all(
        isinstance(x, str) and x.strip() for x in raw_dict.get("evidence_spans", [])
    ):
        errors.append("evidence_spans must be a non-empty list of strings")
    if not isinstance(raw_dict.get("decision"), str):
        errors.append("decision must be a string")
    conf = raw_dict.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        errors.append("confidence must be a float in [0.0, 1.0]")

    # Verify non-empty rationales on each criterion evaluation
    evals = raw_dict.get("criteria_evaluations")
    if isinstance(evals, list):
        for idx, item in enumerate(evals):
            if not isinstance(item, dict):
                errors.append(f"criteria_evaluations[{idx}] must be an object")
                continue
            rationale = item.get("rationale")
            if not isinstance(rationale, str) or len(rationale.strip()) < 8:
                errors.append(f"criteria_evaluations[{idx}].rationale must be a non-empty rationale (>=8 chars)")

    parsed: AdjudicationOutput | None = None
    if not errors:
        try:
            parsed = AdjudicationOutput.model_validate(raw_dict)
        except ValidationError as exc:
            errors.extend(err["msg"] for err in exc.errors())

    if parsed is not None and not errors:
        return FormatRewardResult(
            score=1.0,
            valid_json=True,
            schema_valid=True,
            parsed=parsed,
            raw_dict=raw_dict,
            errors=(),
        )

    present_keys = sum(1 for k in REQUIRED_TOP_LEVEL_KEYS if k in raw_dict)
    partial_score = round(-0.2 + 0.45 * (present_keys / len(REQUIRED_TOP_LEVEL_KEYS)), 4)
    return FormatRewardResult(
        score=partial_score,
        valid_json=True,
        schema_valid=False,
        parsed=None,
        raw_dict=raw_dict,
        errors=tuple(errors),
    )
