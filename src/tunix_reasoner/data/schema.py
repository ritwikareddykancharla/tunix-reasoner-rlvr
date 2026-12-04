"""Pydantic schemas for synthetic clinical coverage policies and model outputs."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CurriculumTier(StrEnum):
    """Four-stage curriculum difficulty tiers for policy reasoning."""

    TIER1_SINGLE_CLAUSE = "tier1_single_clause"
    TIER2_MULTI_CRITERIA = "tier2_multi_criteria"
    TIER3_AMENDED_POLICY = "tier3_amended_policy"
    TIER4_MISSING_EVIDENCE_ESCALATION = "tier4_missing_evidence_escalation"


class Decision(StrEnum):
    """Regulated adjudication outcomes."""

    APPROVE = "APPROVE"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


class FactStatus(StrEnum):
    """Availability status of a synthetic clinical evidence fact."""

    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    MISSING = "MISSING"


class PolicyClause(BaseModel):
    """A single verbatim coverage policy clause."""

    clause_id: str = Field(..., min_length=3)
    section: str = Field(..., min_length=1)
    text: str = Field(..., min_length=10)
    effective_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    supersedes: str | None = Field(default=None)


class ClinicalFact(BaseModel):
    """A synthetic, de-identified clinical record observation (zero PHI)."""

    fact_id: str = Field(..., min_length=3)
    criterion_key: str = Field(..., min_length=2)
    label: str = Field(..., min_length=2)
    value: str
    status: FactStatus
    verbatim_note: str = Field(..., min_length=5)


class CriterionRule(BaseModel):
    """Machine-checkable policy criterion linked to an exact clause."""

    criterion_key: str
    clause_id: str
    description: str
    required_value: str
    comparator: Literal["eq", "gte", "lte", "in", "documented"]
    mandatory: bool = True


class PolicyCase(BaseModel):
    """A complete synthetic policy adjudication case with deterministic ground truth."""

    case_id: str = Field(..., pattern=r"^SYN-[A-Z0-9-]+$")
    split: Literal["train", "eval"]
    tier: CurriculumTier
    domain: str
    policy_id: str
    policy_title: str
    policy_clauses: list[PolicyClause] = Field(..., min_length=1)
    clinical_facts: list[ClinicalFact] = Field(..., min_length=1)
    required_criteria: list[CriterionRule] = Field(..., min_length=1)
    ground_truth_decision: Decision
    ground_truth_clauses: list[str] = Field(..., min_length=1)
    missing_evidence_flag: bool = False
    missing_criteria_keys: list[str] = Field(default_factory=list)
    amendment_active: bool = False

    def clause_map(self) -> dict[str, PolicyClause]:
        """Return lookup table mapping clause_id -> PolicyClause."""
        return {c.clause_id: c for c in self.policy_clauses}

    def fact_map(self) -> dict[str, ClinicalFact]:
        """Return lookup table mapping criterion_key -> ClinicalFact."""
        return {f.criterion_key: f for f in self.clinical_facts}


class CriterionEvaluation(BaseModel):
    """Per-criterion structured reasoning trace emitted by the policy SLM."""

    criterion_key: str = Field(..., min_length=1)
    status: Literal["MET", "NOT_MET", "MISSING"]
    rationale: str = Field(..., min_length=8)
    clause_id: str = Field(..., min_length=3)


class AdjudicationOutput(BaseModel):
    """Strict JSON schema required from policy-reasoning SLMs."""

    criteria_evaluations: list[CriterionEvaluation] = Field(..., min_length=1)
    cited_clauses: list[str] = Field(..., min_length=1)
    evidence_spans: list[str] = Field(..., min_length=1)
    decision: Decision
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("cited_clauses", "evidence_spans")
    @classmethod
    def _non_empty_strings(cls, values: list[str]) -> list[str]:
        for v in values:
            if not isinstance(v, str) or not v.strip():
                raise ValueError("All cited_clauses and evidence_spans must be non-empty strings.")
        return values
