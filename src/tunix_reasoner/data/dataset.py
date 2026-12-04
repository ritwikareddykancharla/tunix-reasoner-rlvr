"""Dataset I/O, prompt construction, tier indexing, and zero-PHI hygiene guards."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from tunix_reasoner.data.schema import CurriculumTier, PolicyCase

# Strict PHI / PII detection patterns (HIPAA Safe Harbor identifiers)
_PHI_PATTERNS: dict[str, re.Pattern[str]] = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "mrn": re.compile(r"\bMRN[:#\s-]*\d{5,}\b", re.IGNORECASE),
    "dob_label": re.compile(r"\b(?:DOB|Date of Birth)[:\s]+\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", re.IGNORECASE),
    "patient_name_label": re.compile(r"\bPatient Name[:\s]+[A-Z][a-z]+\s+[A-Z][a-z]+\b"),
    "street_address": re.compile(
        r"\b\d{1,5}\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln)\b"
    ),
}


def scan_text_for_phi(text: str) -> list[str]:
    """Return list of matched PHI pattern names found in text (empty means clean)."""
    findings: list[str] = []
    for name, pattern in _PHI_PATTERNS.items():
        if pattern.search(text):
            findings.append(name)
    return findings


def assert_zero_phi(cases: Iterable[PolicyCase]) -> None:
    """Raise ValueError if any serialized PolicyCase triggers a HIPAA PHI detector."""
    for case in cases:
        blob = case.model_dump_json()
        findings = scan_text_for_phi(blob)
        if findings:
            raise ValueError(
                f"PHI pattern(s) {findings} detected in case {case.case_id}. "
                "All datasets must remain 100% synthetic and zero-PHI."
            )


def save_cases_jsonl(cases: Iterable[PolicyCase], path: str | Path) -> Path:
    """Serialize PolicyCase objects to newline-delimited JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(case.model_dump_json() + "\n")
    return out


def load_cases_jsonl(path: str | Path) -> list[PolicyCase]:
    """Load PolicyCase objects from JSONL with strict Pydantic schema validation."""
    src = Path(path)
    cases: list[PolicyCase] = []
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            cases.append(PolicyCase.model_validate(json.loads(stripped)))
    return cases


def format_policy_prompt(case: PolicyCase) -> str:
    """Format a PolicyCase into a structured clinical policy adjudication prompt."""
    clause_lines = []
    for clause in case.policy_clauses:
        sup = f" [SUPERSEDES {clause.supersedes}]" if clause.supersedes else ""
        clause_lines.append(
            f"- [{clause.clause_id}] ({clause.section}, effective {clause.effective_date}{sup}): {clause.text}"
        )

    fact_lines = []
    for fact in case.clinical_facts:
        fact_lines.append(
            f"- {fact.criterion_key} ({fact.label}) | status={fact.status.value} | value={fact.value} | note={fact.verbatim_note}"
        )

    return (
        "You are a regulated healthcare coverage policy adjudication engine.\n"
        "Evaluate every policy criterion using ONLY the provided policy clauses and synthetic clinical facts.\n"
        "Rules:\n"
        "1. Superseding amendments override historical base clauses.\n"
        "2. If any mandatory criterion has status=MISSING, you MUST output decision='ESCALATE' (never DENY).\n"
        "3. Cite exact clause IDs and verbatim quotes from the policy clauses.\n"
        "4. Respond strictly with valid JSON matching keys: "
        "criteria_evaluations, cited_clauses, evidence_spans, decision, confidence.\n\n"
        f"CASE_ID: {case.case_id}\n"
        f"POLICY: {case.policy_id} — {case.policy_title}\n"
        "POLICY_CLAUSES:\n"
        + "\n".join(clause_lines)
        + "\n\nCLINICAL_FACTS:\n"
        + "\n".join(fact_lines)
        + "\n\nJSON_ADJUDICATION:"
    )


class PolicyDataset:
    """In-memory indexed dataset supporting tier-stratified curriculum sampling."""

    def __init__(self, cases: list[PolicyCase]) -> None:
        self.cases = cases
        self._by_tier: dict[CurriculumTier, list[PolicyCase]] = {
            tier: [] for tier in CurriculumTier
        }
        for case in cases:
            self._by_tier[case.tier].append(case)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> PolicyDataset:
        return cls(load_cases_jsonl(path))

    def __len__(self) -> int:
        return len(self.cases)

    def by_tier(self, tier: CurriculumTier) -> list[PolicyCase]:
        return self._by_tier[tier]

    def summary(self) -> dict[str, dict[str, int]]:
        tier_counts = Counter(c.tier.value for c in self.cases)
        decision_counts = Counter(c.ground_truth_decision.value for c in self.cases)
        domain_counts = Counter(c.domain for c in self.cases)
        return {
            "tiers": dict(tier_counts),
            "decisions": dict(decision_counts),
            "domains": dict(domain_counts),
        }
