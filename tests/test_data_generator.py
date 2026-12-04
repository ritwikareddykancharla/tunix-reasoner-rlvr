"""Tests for synthetic clinical/policy criteria generation, JSONL I/O, and zero-PHI guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from tunix_reasoner.data import (
    CurriculumTier,
    Decision,
    PolicyDataset,
    assert_zero_phi,
    format_policy_prompt,
    load_cases_jsonl,
    scan_text_for_phi,
)
from tunix_reasoner.data.generator import generate_datasets, generate_split


def test_deterministic_split_generation_and_balance() -> None:
    split_a = generate_split(split="eval", total_cases=200, seed=202699)
    split_b = generate_split(split="eval", total_cases=200, seed=202699)

    assert len(split_a) == 200
    assert [c.model_dump_json() for c in split_a] == [c.model_dump_json() for c in split_b]

    ds = PolicyDataset(split_a)
    summary = ds.summary()
    for tier in CurriculumTier:
        assert summary["tiers"][tier.value] == 50

    # Verify Tier 3 always has superseding amendments and Tier 4 always requires ESCALATE
    for case in ds.by_tier(CurriculumTier.TIER3_AMENDED_POLICY):
        assert case.amendment_active is True
        assert any(c.supersedes is not None for c in case.policy_clauses)

    for case in ds.by_tier(CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION):
        assert case.missing_evidence_flag is True
        assert case.ground_truth_decision == Decision.ESCALATE
        assert len(case.missing_criteria_keys) >= 1


def test_jsonl_roundtrip_and_prompt_formatting(tmp_path: Path) -> None:
    train_path, eval_path = generate_datasets(output_dir=tmp_path, n_train=60, n_eval=20)
    train_cases = load_cases_jsonl(train_path)
    eval_cases = load_cases_jsonl(eval_path)

    assert len(train_cases) == 60
    assert len(eval_cases) == 20
    assert_zero_phi(train_cases)
    assert_zero_phi(eval_cases)

    prompt = format_policy_prompt(eval_cases[0])
    assert eval_cases[0].case_id in prompt
    assert eval_cases[0].policy_id in prompt
    assert "JSON_ADJUDICATION:" in prompt


@pytest.mark.parametrize(
    ("dirty_text", "expected_pattern"),
    [
        ("Patient SSN 123-45-6789 documented.", "ssn"),
        ("Contact jane.doe@hospital.org for records.", "email"),
        ("Callback number (415) 555-0192.", "phone"),
        ("Chart MRN: 9845123 attached.", "mrn"),
        ("DOB: 04/12/1979 verified.", "dob_label"),
        ("Patient Name: John Smith seen today.", "patient_name_label"),
        ("Resides at 742 Evergreen Street.", "street_address"),
    ],
)
def test_zero_phi_scanner_detects_hipaa_identifiers(
    dirty_text: str, expected_pattern: str
) -> None:
    findings = scan_text_for_phi(dirty_text)
    assert expected_pattern in findings
