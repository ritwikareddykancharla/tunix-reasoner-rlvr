"""Tests for all 4 programmatic RLVR rewards, asymmetric safety calibration, and ablations."""

from __future__ import annotations

import json

from tunix_reasoner.data.generator import generate_split
from tunix_reasoner.data.schema import CurriculumTier, Decision, PolicyCase
from tunix_reasoner.rewards import (
    CompositeRewardEngine,
    RewardConfig,
    adjudication_accuracy_reward,
    calibration_penalty,
    format_schema_reward,
    grounded_citation_reward,
)


def _make_valid_json(
    case: PolicyCase,
    decision: Decision | None = None,
    confidence: float = 0.88,
    cited_clauses: list[str] | None = None,
    evidence_spans: list[str] | None = None,
    rationale: str = "Verified clinical criterion directly against active coverage clause.",
) -> str:
    clauses = cited_clauses if cited_clauses is not None else list(case.ground_truth_clauses)
    cmap = case.clause_map()
    spans = (
        evidence_spans
        if evidence_spans is not None
        else [cmap[cid].text for cid in case.ground_truth_clauses if cid in cmap]
    )
    payload = {
        "criteria_evaluations": [
            {
                "criterion_key": rule.criterion_key,
                "status": "MISSING" if case.missing_evidence_flag else "MET",
                "rationale": rationale,
                "clause_id": rule.clause_id,
            }
            for rule in case.required_criteria
        ],
        "cited_clauses": clauses,
        "evidence_spans": spans,
        "decision": (decision or case.ground_truth_decision).value,
        "confidence": confidence,
    }
    return json.dumps(payload)


def test_format_schema_reward_strict_validation() -> None:
    case = generate_split("eval", 16, seed=11)[0]
    good = _make_valid_json(case)
    res_good = format_schema_reward(good)
    assert res_good.schema_valid is True
    assert res_good.score == 1.0
    assert res_good.parsed is not None

    # Fenced JSON also supported
    res_fenced = format_schema_reward(f"```json\n{good}\n```")
    assert res_fenced.schema_valid is True
    assert res_fenced.score == 1.0

    # Non-JSON gets -0.5
    res_bad = format_schema_reward("I think we should approve this claim.")
    assert res_bad.valid_json is False
    assert res_bad.score == -0.5

    # Short/empty rationale rejected
    short_rat = _make_valid_json(case, rationale="ok")
    res_short = format_schema_reward(short_rat)
    assert res_short.schema_valid is False
    assert res_short.score < 1.0

    # Boolean masquerading as float rejected
    raw = json.loads(good)
    raw["confidence"] = True
    res_bool = format_schema_reward(json.dumps(raw))
    assert res_bool.schema_valid is False


def test_grounded_citation_reward_detects_hallucinations_and_superseded_clauses() -> None:
    cases = generate_split("eval", 20, seed=22)
    tier3_case = next(c for c in cases if c.tier == CurriculumTier.TIER3_AMENDED_POLICY)

    # Perfect verbatim citations
    good_parsed = format_schema_reward(_make_valid_json(tier3_case)).parsed
    res_good = grounded_citation_reward(tier3_case, good_parsed)
    assert res_good.score == 1.0
    assert res_good.hallucinated_clause_ids == ()
    assert res_good.cited_superseded_only is False

    # Hallucinated clause ID & fabricated quote
    halluc_json = _make_valid_json(
        tier3_case,
        cited_clauses=["FAKE-CLAUSE-999"],
        evidence_spans=["Completely fabricated quote not present in policy text."],
    )
    res_halluc = grounded_citation_reward(tier3_case, format_schema_reward(halluc_json).parsed)
    assert "FAKE-CLAUSE-999" in res_halluc.hallucinated_clause_ids
    assert res_halluc.ungrounded_evidence_spans == 1
    assert res_halluc.score < 0.0

    # Citing only superseded base clause on Tier 3 amended policy
    superseded_id = next(c.supersedes for c in tier3_case.policy_clauses if c.supersedes)
    assert superseded_id is not None
    sup_json = _make_valid_json(
        tier3_case,
        cited_clauses=[superseded_id],
        evidence_spans=[tier3_case.clause_map()[superseded_id].text],
    )
    # Also replace criteria_evaluations clause_ids to avoid citing the amendment
    raw = json.loads(sup_json)
    for ev in raw["criteria_evaluations"]:
        ev["clause_id"] = superseded_id
    res_sup = grounded_citation_reward(tier3_case, format_schema_reward(json.dumps(raw)).parsed)
    assert res_sup.cited_superseded_only is True
    assert res_sup.score < res_good.score


def test_adjudication_and_asymmetric_calibration_penalty() -> None:
    cases = generate_split("eval", 20, seed=33)
    tier4_case = next(
        c for c in cases if c.tier == CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION
    )
    assert tier4_case.missing_evidence_flag is True

    # Correct ESCALATE earns +1.0 adjudication and +1.0 calibration
    esc_parsed = format_schema_reward(
        _make_valid_json(tier4_case, decision=Decision.ESCALATE, confidence=0.68)
    ).parsed
    assert adjudication_accuracy_reward(tier4_case, esc_parsed).score == 1.0
    cal_esc = calibration_penalty(tier4_case, esc_parsed)
    assert cal_esc.score == 1.0
    assert cal_esc.is_confident_false_denial is False

    # Confident wrong DENY on missing evidence incurs heavy -1.5 asymmetric safety penalty!
    conf_deny_parsed = format_schema_reward(
        _make_valid_json(tier4_case, decision=Decision.DENY, confidence=0.93)
    ).parsed
    assert adjudication_accuracy_reward(tier4_case, conf_deny_parsed).score == -1.0
    cal_conf_deny = calibration_penalty(tier4_case, conf_deny_parsed)
    assert cal_conf_deny.score == -1.5
    assert cal_conf_deny.is_confident_false_denial is True

    # Uncertain wrong DENY incurs softer -0.75 penalty than confident wrong DENY
    low_deny_parsed = format_schema_reward(
        _make_valid_json(tier4_case, decision=Decision.DENY, confidence=0.52)
    ).parsed
    cal_low_deny = calibration_penalty(tier4_case, low_deny_parsed)
    assert cal_low_deny.score == -0.75
    assert cal_low_deny.is_confident_false_denial is False
    assert cal_low_deny.is_false_denial_on_missing is True


def test_composite_reward_ablation_toggles_and_length_guard() -> None:
    cases = generate_split("eval", 20, seed=44)
    tier4_case = next(
        c for c in cases if c.tier == CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION
    )
    conf_deny_json = _make_valid_json(tier4_case, decision=Decision.DENY, confidence=0.95)

    full_engine = CompositeRewardEngine(RewardConfig())
    no_cal_engine = CompositeRewardEngine(RewardConfig(enable_calibration_reward=False))
    outcome_only_engine = CompositeRewardEngine(
        RewardConfig(
            enable_format_reward=False,
            enable_citation_reward=False,
            enable_adjudication_reward=True,
            enable_calibration_reward=False,
            enable_length_guard=False,
        )
    )

    b_full = full_engine.score(tier4_case, conf_deny_json)
    b_no_cal = no_cal_engine.score(tier4_case, conf_deny_json)
    b_outcome = outcome_only_engine.score(tier4_case, conf_deny_json)

    # Full composite punishes confident false denial strictly harder than without calibration
    assert b_full.total_reward < b_no_cal.total_reward
    assert b_outcome.total_reward == -0.45

    # Length-hacking guard penalizes artificially bloated completions
    bloated_rationale = "Repeated verbose policy rationale padding text. " * 60
    bloated_json = _make_valid_json(tier4_case, decision=Decision.ESCALATE, rationale=bloated_rationale)
    concise_json = _make_valid_json(tier4_case, decision=Decision.ESCALATE)
    b_bloated = full_engine.score(tier4_case, bloated_json)
    b_concise = full_engine.score(tier4_case, concise_json)
    assert b_bloated.length_penalty > 0.0
    assert b_bloated.total_reward < b_concise.total_reward
