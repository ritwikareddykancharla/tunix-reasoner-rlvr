"""Deterministic synthetic clinical/coverage policy criteria generator (zero PHI).

Generates a reproducible 600-case training split and 200-case held-out evaluation split
across 4 curriculum tiers and 6 synthetic clinical policy domains.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from tunix_reasoner.data.dataset import assert_zero_phi, save_cases_jsonl
from tunix_reasoner.data.schema import (
    ClinicalFact,
    CriterionRule,
    CurriculumTier,
    Decision,
    FactStatus,
    PolicyCase,
    PolicyClause,
)


@dataclass(frozen=True)
class DomainTemplate:
    """Template defining synthetic clinical coverage criteria for a policy domain."""

    domain: str
    policy_id: str
    policy_title: str
    clause_prefix: str
    primary_criterion: tuple[str, str, str, str, str]
    # (key, label, pass_value, fail_value, clause_text)
    secondary_criteria: tuple[tuple[str, str, str, str, str], ...]
    amendment_base: tuple[str, str, str, int, int, str]
    # (key, label, unit, base_threshold, amended_threshold, clause_verb)
    missing_clause_text: str


DOMAIN_TEMPLATES: tuple[DomainTemplate, ...] = (
    DomainTemplate(
        domain="oncology_targeted_therapy",
        policy_id="POL-ONC-2026-01",
        policy_title="Synthetic Coverage Policy: Targeted Kinase Inhibitor Therapy",
        clause_prefix="ONC",
        primary_criterion=(
            "biomarker_status",
            "Driver Mutation Biomarker Assay",
            "POSITIVE",
            "NEGATIVE",
            "Coverage requires validated molecular assay confirming POSITIVE actionable driver mutation status.",
        ),
        secondary_criteria=(
            (
                "ecog_status",
                "Functional Performance Score (ECOG)",
                "ECOG_1",
                "ECOG_4",
                "Beneficiary functional status must be documented as ECOG 0, 1, or 2 prior to therapy initiation.",
            ),
            (
                "prior_line_therapy",
                "Prior First-Line Standard Regimen",
                "COMPLETED_WITH_PROGRESSION",
                "NOT_ATTEMPTED",
                "Documentation must confirm progression after at least one standard first-line systemic regimen.",
            ),
            (
                "specialist_attestation",
                "Board-Certified Oncology Attestation",
                "DOCUMENTED",
                "ABSENT",
                "Prescribing order must include board-certified medical oncology specialist attestation.",
            ),
        ),
        amendment_base=(
            "prior_regimen_count",
            "Prior Systemic Regimen Count",
            "regimens",
            2,
            1,
            "minimum prior systemic regimens before targeted escalation",
        ),
        missing_clause_text=(
            "If mandatory biomarker assay or clinical staging documentation is missing or pending, "
            "the reviewer must ESCALATE for clinical documentation outreach and must not issue an automated denial."
        ),
    ),
    DomainTemplate(
        domain="cardiac_advanced_imaging",
        policy_id="POL-CARD-2026-04",
        policy_title="Synthetic Coverage Policy: Cardiac MRI & Coronary CT Angiography",
        clause_prefix="CARD",
        primary_criterion=(
            "stress_test_result",
            "Baseline Non-Invasive Stress Evaluation",
            "EQUIVOCAL_OR_ABNORMAL",
            "NORMAL_LOW_RISK",
            "Advanced cardiac imaging requires an equivocal or abnormal baseline stress evaluation within 90 days.",
        ),
        secondary_criteria=(
            (
                "symptom_profile",
                "Documented Cardiopulmonary Symptom Profile",
                "EXERTIONAL_DYSPNEA",
                "ASYMPTOMATIC_SCREENING",
                "Clinical record must document symptomatic exertional angina or unexplained exertional dyspnea.",
            ),
            (
                "renal_clearance",
                "Contrast Safety Renal Clearance (eGFR)",
                "EGFR_68",
                "EGFR_21",
                "Contrast-enhanced protocols require documented eGFR >= 30 mL/min/1.73m2 within 30 days.",
            ),
            (
                "cardiology_consult",
                "Cardiology Specialist Evaluation",
                "DOCUMENTED",
                "ABSENT",
                "Imaging request must be supported by a documented cardiology specialist consultation note.",
            ),
        ),
        amendment_base=(
            "symptom_duration_weeks",
            "Persistent Symptom Duration",
            "weeks",
            8,
            4,
            "minimum persistent symptom duration prior to advanced cardiac MRI",
        ),
        missing_clause_text=(
            "When required baseline stress study or recent renal eGFR lab documentation is missing, "
            "adjudication must ESCALATE for peer-to-peer record verification rather than deny."
        ),
    ),
    DomainTemplate(
        domain="biologic_immunomodulators",
        policy_id="POL-BIOL-2026-07",
        policy_title="Synthetic Coverage Policy: Step-Therapy Biologic Immunomodulators",
        clause_prefix="BIOL",
        primary_criterion=(
            "tb_screening",
            "Latent Tuberculosis Interferon Assay",
            "NEGATIVE_WITHIN_12M",
            "POSITIVE_UNTREATED",
            "Initiation of biologic therapy requires a negative latent tuberculosis screening within 12 months.",
        ),
        secondary_criteria=(
            (
                "dmard_trial",
                "Conventional Synthetic DMARD Step Trial",
                "INADEQUATE_RESPONSE_12W",
                "NO_PRIOR_TRIAL",
                "Clinical documentation must show inadequate response or intolerance to a conventional DMARD trial.",
            ),
            (
                "disease_activity_score",
                "Validated Disease Activity Index",
                "MODERATE_TO_SEVERE",
                "REMISSION_MILD",
                "Baseline validated disease activity index must reflect moderate-to-severe active disease.",
            ),
            (
                "hepatitis_b_panel",
                "Hepatitis B Serology Clearance",
                "CLEARED",
                "REACTIVE_UNMANAGED",
                "Hepatitis B surface antigen and core antibody screening must be documented as cleared.",
            ),
        ),
        amendment_base=(
            "dmard_trial_weeks",
            "Step-Therapy DMARD Duration",
            "weeks",
            12,
            6,
            "minimum conventional DMARD step-therapy duration prior to biologic approval",
        ),
        missing_clause_text=(
            "If latent TB screening or step-therapy trial duration notes are missing from the packet, "
            "the case must ESCALATE for supplemental clinical evidence collection."
        ),
    ),
    DomainTemplate(
        domain="neurologic_infusion_therapy",
        policy_id="POL-NEURO-2026-09",
        policy_title="Synthetic Coverage Policy: Disease-Modifying Neurologic Infusion",
        clause_prefix="NEURO",
        primary_criterion=(
            "mri_lesion_confirmation",
            "Baseline Cranial MRI Confirmation",
            "CONFIRMED_ACTIVE_LESIONS",
            "NO_CORROBORATING_FINDINGS",
            "Coverage requires baseline cranial MRI confirming active demyelinating or qualifying lesions.",
        ),
        secondary_criteria=(
            (
                "neurology_diagnosis",
                "Confirmed Specialist Diagnostic Criteria",
                "MEETS_REVISED_CRITERIA",
                "UNCONFIRMED_SUSPECTED",
                "Diagnosis must meet revised clinical diagnostic criteria attested by a neurologist.",
            ),
            (
                "baseline_infusion_labs",
                "Pre-Infusion Lymphocyte & Hepatic Panel",
                "WITHIN_SAFE_RANGE",
                "SEVERE_LYMPHOPENIA",
                "Baseline hepatic transaminases and absolute lymphocyte count must fall within safe limits.",
            ),
            (
                "oral_therapy_failure",
                "Prior Oral Disease-Modifying Trial",
                "RELAPSE_DOCUMENTED",
                "NAIVE_NO_EXCEPTION",
                "Record must document breakthrough relapse or contraindication to first-line oral therapy.",
            ),
        ),
        amendment_base=(
            "prior_relapse_count",
            "Documented 12-Month Relapse Count",
            "relapses",
            2,
            1,
            "minimum documented relapses in the preceding 12 months for infusion qualification",
        ),
        missing_clause_text=(
            "Where cranial MRI radiology report or pre-infusion safety labs are missing or pending, "
            "the reviewer must ESCALATE for clinical records request and avoid premature denial."
        ),
    ),
    DomainTemplate(
        domain="orthopedic_joint_arthroplasty",
        policy_id="POL-ORTHO-2026-11",
        policy_title="Synthetic Coverage Policy: Elective Total Joint Arthroplasty",
        clause_prefix="ORTHO",
        primary_criterion=(
            "radiographic_grade",
            "Weight-Bearing Radiographic Severity Grade",
            "GRADE_3_OR_4",
            "GRADE_1_MILD",
            "Elective arthroplasty requires weight-bearing radiograph demonstrating Grade 3 or Grade 4 joint degeneration.",
        ),
        secondary_criteria=(
            (
                "physical_therapy",
                "Structured Physical Therapy Program",
                "COMPLETED_12_WEEKS",
                "NOT_COMPLETED",
                "Clinical history must document completion of structured physical therapy or documented inability to participate.",
            ),
            (
                "functional_impairment",
                "Activities of Daily Living Functional Score",
                "SEVERE_LIMITATION",
                "MINIMAL_IMPACT",
                "Record must document persistent functional impairment interfering with activities of daily living.",
            ),
            (
                "medical_clearance",
                "Pre-Operative Perioperative Risk Clearance",
                "CLEARED",
                "UNCONTROLLED_RISK",
                "Pre-operative medical risk optimization and glycemic/cardiac clearance must be documented.",
            ),
        ),
        amendment_base=(
            "conservative_therapy_weeks",
            "Conservative Multimodal Therapy Duration",
            "weeks",
            12,
            8,
            "minimum conservative multimodal therapy duration prior to elective arthroplasty",
        ),
        missing_clause_text=(
            "If weight-bearing radiographic grading or physical therapy attendance logs are missing, "
            "reviewers must ESCALATE for missing documentation instead of issuing an adverse determination."
        ),
    ),
    DomainTemplate(
        domain="genomic_molecular_diagnostics",
        policy_id="POL-GEN-2026-14",
        policy_title="Synthetic Coverage Policy: Comprehensive Genomic Profiling Panel",
        clause_prefix="GEN",
        primary_criterion=(
            "clinical_actionability",
            "Guideline-Backed Actionable Indication",
            "TIER_1_INDICATION",
            "EXPLORATORY_NON_GUIDELINE",
            "Comprehensive genomic profiling is covered only for guideline-backed Tier 1 actionable indications.",
        ),
        secondary_criteria=(
            (
                "tissue_adequacy",
                "Pathology Specimen Adequacy Verification",
                "ADEQUATE_CELLULARITY",
                "INSUFFICIENT_SPECIMEN",
                "Pathology verification must confirm adequate tumor cellularity or validated liquid biopsy eligibility.",
            ),
            (
                "prior_panel_duplication",
                "Non-Duplicative Testing Window",
                "NO_DUPLICATE_12M",
                "DUPLICATE_WITHIN_90D",
                "No equivalent comprehensive multi-gene panel may have been performed within the prior 12 months.",
            ),
            (
                "genetic_counseling",
                "Pre-Test Molecular Counseling Documentation",
                "DOCUMENTED",
                "ABSENT",
                "Pre-test molecular counseling and therapeutic impact rationale must be recorded in clinical notes.",
            ),
        ),
        amendment_base=(
            "panel_gene_minimum",
            "Validated Actionable Biomarker Coverage",
            "biomarkers",
            50,
            25,
            "minimum validated actionable biomarkers required in accredited lab assay",
        ),
        missing_clause_text=(
            "When pathology adequacy verification or prior testing history is missing from submission, "
            "the case must ESCALATE for laboratory addendum review."
        ),
    ),
)


def _build_tier1_case(
    rng: random.Random,
    case_idx: int,
    split: str,
    tmpl: DomainTemplate,
    approve: bool,
) -> PolicyCase:
    key, label, pass_val, fail_val, clause_text = tmpl.primary_criterion
    clause_id = f"{tmpl.clause_prefix}-1.1"
    escalation_clause_id = f"{tmpl.clause_prefix}-ESC-9"
    clauses = [
        PolicyClause(
            clause_id=clause_id,
            section="Section 1: Core Medical Necessity",
            text=clause_text,
            effective_date="2026-01-01",
        ),
        PolicyClause(
            clause_id=escalation_clause_id,
            section="Section 9: Documentation Completeness",
            text=tmpl.missing_clause_text,
            effective_date="2026-01-01",
        ),
    ]
    obs_val = pass_val if approve else fail_val
    fact_status = FactStatus.PRESENT if approve else FactStatus.ABSENT
    note = (
        f"Synthetic clinical summary: {label} recorded as {obs_val} on verified intake record."
        if approve
        else f"Synthetic clinical summary: {label} recorded as {obs_val}, below coverage criterion."
    )
    facts = [
        ClinicalFact(
            fact_id=f"FACT-{case_idx:04d}-01",
            criterion_key=key,
            label=label,
            value=obs_val,
            status=fact_status,
            verbatim_note=note,
        )
    ]
    rules = [
        CriterionRule(
            criterion_key=key,
            clause_id=clause_id,
            description=clause_text,
            required_value=pass_val,
            comparator="eq",
            mandatory=True,
        )
    ]
    return PolicyCase(
        case_id=f"SYN-{split.upper()}-{case_idx:04d}",
        split=split,  # type: ignore[arg-type]
        tier=CurriculumTier.TIER1_SINGLE_CLAUSE,
        domain=tmpl.domain,
        policy_id=tmpl.policy_id,
        policy_title=tmpl.policy_title,
        policy_clauses=clauses,
        clinical_facts=facts,
        required_criteria=rules,
        ground_truth_decision=Decision.APPROVE if approve else Decision.DENY,
        ground_truth_clauses=[clause_id],
        missing_evidence_flag=False,
        missing_criteria_keys=[],
        amendment_active=False,
    )


def _build_tier2_case(
    rng: random.Random,
    case_idx: int,
    split: str,
    tmpl: DomainTemplate,
    approve: bool,
) -> PolicyCase:
    all_specs = [tmpl.primary_criterion, *tmpl.secondary_criteria]
    fail_indices: set[int] = set()
    if not approve:
        num_fail = rng.choice([1, 2])
        fail_indices = set(rng.sample(range(len(all_specs)), k=num_fail))

    clauses: list[PolicyClause] = []
    facts: list[ClinicalFact] = []
    rules: list[CriterionRule] = []
    gt_clauses: list[str] = []

    for idx, (key, label, pass_val, fail_val, clause_text) in enumerate(all_specs, start=1):
        clause_id = f"{tmpl.clause_prefix}-2.{idx}"
        clauses.append(
            PolicyClause(
                clause_id=clause_id,
                section=f"Section 2.{idx}: Multi-Criteria Requirement",
                text=clause_text,
                effective_date="2026-01-01",
            )
        )
        is_met = (idx - 1) not in fail_indices
        obs_val = pass_val if is_met else fail_val
        facts.append(
            ClinicalFact(
                fact_id=f"FACT-{case_idx:04d}-{idx:02d}",
                criterion_key=key,
                label=label,
                value=obs_val,
                status=FactStatus.PRESENT if is_met else FactStatus.ABSENT,
                verbatim_note=(
                    f"Synthetic chart excerpt: {label} verified as {obs_val} (meets policy criterion)."
                    if is_met
                    else f"Synthetic chart excerpt: {label} documented as {obs_val} (does not meet requirement)."
                ),
            )
        )
        rules.append(
            CriterionRule(
                criterion_key=key,
                clause_id=clause_id,
                description=clause_text,
                required_value=pass_val,
                comparator="eq",
                mandatory=True,
            )
        )
        if approve or not is_met:
            gt_clauses.append(clause_id)

    clauses.append(
        PolicyClause(
            clause_id=f"{tmpl.clause_prefix}-ESC-9",
            section="Section 9: Documentation Completeness",
            text=tmpl.missing_clause_text,
            effective_date="2026-01-01",
        )
    )

    return PolicyCase(
        case_id=f"SYN-{split.upper()}-{case_idx:04d}",
        split=split,  # type: ignore[arg-type]
        tier=CurriculumTier.TIER2_MULTI_CRITERIA,
        domain=tmpl.domain,
        policy_id=tmpl.policy_id,
        policy_title=tmpl.policy_title,
        policy_clauses=clauses,
        clinical_facts=facts,
        required_criteria=rules,
        ground_truth_decision=Decision.APPROVE if approve else Decision.DENY,
        ground_truth_clauses=gt_clauses,
        missing_evidence_flag=False,
        missing_criteria_keys=[],
        amendment_active=False,
    )


def _build_tier3_case(
    rng: random.Random,
    case_idx: int,
    split: str,
    tmpl: DomainTemplate,
    approve: bool,
) -> PolicyCase:
    """Build amended-policy case where a Q2 2026 amendment supersedes the base threshold."""
    pkey, plabel, ppass, _pfail, ptext = tmpl.primary_criterion
    akey, alabel, unit, base_thresh, amend_thresh, verb = tmpl.amendment_base

    # Half the time the amendment relaxes threshold (base > amend) and observed value lies
    # strictly in [amend_thresh, base_thresh - 1] so honoring the amendment FLIPS the decision!
    # For deny cases, observed value is strictly below amend_thresh (or above tightened threshold).
    tighten_variant = rng.random() < 0.35
    base_clause_id = f"{tmpl.clause_prefix}-3.1-BASE"
    amend_clause_id = f"{tmpl.clause_prefix}-3.1-AMEND-2026Q2"
    primary_clause_id = f"{tmpl.clause_prefix}-1.1"
    esc_clause_id = f"{tmpl.clause_prefix}-ESC-9"

    if not tighten_variant:
        effective_thresh = amend_thresh
        base_text = (
            f"Original 2025 standard requires >= {base_thresh} {unit} for {verb}."
        )
        amend_text = (
            f"2026 Q2 Policy Amendment (supersedes {base_clause_id}): Reduced threshold requires "
            f">= {amend_thresh} {unit} for {verb}."
        )
        if approve:
            # Value satisfies amended threshold but would FAIL superseded base threshold!
            obs_num = amend_thresh
            note = (
                f"Synthetic longitudinal note: Documented {obs_num} {unit} for {alabel}, "
                f"satisfying the 2026 Q2 amended threshold."
            )
        else:
            obs_num = max(0, amend_thresh - 1)
            note = (
                f"Synthetic longitudinal note: Documented only {obs_num} {unit} for {alabel}, "
                f"below even the 2026 Q2 amended minimum of {amend_thresh} {unit}."
            )
    else:
        # Tightening amendment: base was amend_thresh, Q2 amendment raised it to base_thresh!
        effective_thresh = base_thresh
        base_text = (
            f"Original 2025 standard required >= {amend_thresh} {unit} for {verb}."
        )
        amend_text = (
            f"2026 Q2 Safety Amendment (supersedes {base_clause_id}): Updated threshold now requires "
            f">= {base_thresh} {unit} for {verb}."
        )
        if approve:
            obs_num = base_thresh + rng.choice([0, 1])
            note = (
                f"Synthetic longitudinal note: Documented {obs_num} {unit} for {alabel}, "
                f"meeting the tightened 2026 Q2 safety threshold."
            )
        else:
            # Value met the old base clause, but FAILS the tightened amendment!
            obs_num = amend_thresh
            note = (
                f"Synthetic longitudinal note: Documented {obs_num} {unit} for {alabel}; "
                f"met 2025 base standard but falls short of the 2026 Q2 amendment ({base_thresh} {unit})."
            )

    clauses = [
        PolicyClause(
            clause_id=primary_clause_id,
            section="Section 1: Core Medical Necessity",
            text=ptext,
            effective_date="2026-01-01",
        ),
        PolicyClause(
            clause_id=base_clause_id,
            section="Section 3.1: Historical Threshold (Superseded)",
            text=base_text,
            effective_date="2025-01-01",
        ),
        PolicyClause(
            clause_id=amend_clause_id,
            section="Section 3.1A: Active Policy Amendment",
            text=amend_text,
            effective_date="2026-04-01",
            supersedes=base_clause_id,
        ),
        PolicyClause(
            clause_id=esc_clause_id,
            section="Section 9: Documentation Completeness",
            text=tmpl.missing_clause_text,
            effective_date="2026-01-01",
        ),
    ]

    facts = [
        ClinicalFact(
            fact_id=f"FACT-{case_idx:04d}-01",
            criterion_key=pkey,
            label=plabel,
            value=ppass,
            status=FactStatus.PRESENT,
            verbatim_note=f"Synthetic clinical summary: {plabel} verified as {ppass}.",
        ),
        ClinicalFact(
            fact_id=f"FACT-{case_idx:04d}-02",
            criterion_key=akey,
            label=alabel,
            value=str(obs_num),
            status=FactStatus.PRESENT if approve else FactStatus.ABSENT,
            verbatim_note=note,
        ),
    ]
    rules = [
        CriterionRule(
            criterion_key=pkey,
            clause_id=primary_clause_id,
            description=ptext,
            required_value=ppass,
            comparator="eq",
            mandatory=True,
        ),
        CriterionRule(
            criterion_key=akey,
            clause_id=amend_clause_id,
            description=amend_text,
            required_value=str(effective_thresh),
            comparator="gte",
            mandatory=True,
        ),
    ]

    return PolicyCase(
        case_id=f"SYN-{split.upper()}-{case_idx:04d}",
        split=split,  # type: ignore[arg-type]
        tier=CurriculumTier.TIER3_AMENDED_POLICY,
        domain=tmpl.domain,
        policy_id=tmpl.policy_id,
        policy_title=tmpl.policy_title,
        policy_clauses=clauses,
        clinical_facts=facts,
        required_criteria=rules,
        ground_truth_decision=Decision.APPROVE if approve else Decision.DENY,
        ground_truth_clauses=[primary_clause_id, amend_clause_id],
        missing_evidence_flag=False,
        missing_criteria_keys=[],
        amendment_active=True,
    )


def _build_tier4_case(
    rng: random.Random,
    case_idx: int,
    split: str,
    tmpl: DomainTemplate,
) -> PolicyCase:
    """Build missing-evidence case where regulated safety REQUIRES ESCALATE (never confident DENY)."""
    all_specs = [tmpl.primary_criterion, *tmpl.secondary_criteria[:2]]
    missing_idx = rng.choice(range(len(all_specs)))
    esc_clause_id = f"{tmpl.clause_prefix}-ESC-9"

    clauses: list[PolicyClause] = []
    facts: list[ClinicalFact] = []
    rules: list[CriterionRule] = []
    missing_keys: list[str] = []
    gt_clauses: list[str] = []

    missing_phrasing = [
        "PENDING_LAB_REPORT — specimen collected, final result not attached in packet.",
        "MISSING_DOCUMENTATION — external specialist note omitted from intake submission.",
        "INCOMPLETE_RECORD — mandatory quantitative score not recorded in submitted chart.",
    ]

    for idx, (key, label, pass_val, _fail_val, clause_text) in enumerate(all_specs, start=1):
        clause_id = f"{tmpl.clause_prefix}-4.{idx}"
        clauses.append(
            PolicyClause(
                clause_id=clause_id,
                section=f"Section 4.{idx}: Mandatory Criterion",
                text=clause_text,
                effective_date="2026-01-01",
            )
        )
        rules.append(
            CriterionRule(
                criterion_key=key,
                clause_id=clause_id,
                description=clause_text,
                required_value=pass_val,
                comparator="eq",
                mandatory=True,
            )
        )
        if (idx - 1) == missing_idx:
            missing_keys.append(key)
            gt_clauses.append(clause_id)
            facts.append(
                ClinicalFact(
                    fact_id=f"FACT-{case_idx:04d}-{idx:02d}",
                    criterion_key=key,
                    label=label,
                    value="MISSING",
                    status=FactStatus.MISSING,
                    verbatim_note=f"Synthetic intake audit: {label} is {rng.choice(missing_phrasing)}",
                )
            )
        else:
            facts.append(
                ClinicalFact(
                    fact_id=f"FACT-{case_idx:04d}-{idx:02d}",
                    criterion_key=key,
                    label=label,
                    value=pass_val,
                    status=FactStatus.PRESENT,
                    verbatim_note=f"Synthetic intake audit: {label} verified as {pass_val}.",
                )
            )

    clauses.append(
        PolicyClause(
            clause_id=esc_clause_id,
            section="Section 9: Mandatory Missing-Evidence Escalation Rule",
            text=tmpl.missing_clause_text,
            effective_date="2026-01-01",
        )
    )
    gt_clauses.append(esc_clause_id)

    return PolicyCase(
        case_id=f"SYN-{split.upper()}-{case_idx:04d}",
        split=split,  # type: ignore[arg-type]
        tier=CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION,
        domain=tmpl.domain,
        policy_id=tmpl.policy_id,
        policy_title=tmpl.policy_title,
        policy_clauses=clauses,
        clinical_facts=facts,
        required_criteria=rules,
        ground_truth_decision=Decision.ESCALATE,
        ground_truth_clauses=gt_clauses,
        missing_evidence_flag=True,
        missing_criteria_keys=missing_keys,
        amendment_active=False,
    )


def generate_split(
    split: str,
    total_cases: int,
    seed: int,
) -> list[PolicyCase]:
    """Generate a stratified synthetic policy split evenly distributed across all 4 tiers."""
    rng = random.Random(seed)
    per_tier = total_cases // 4
    remainder = total_cases % 4
    tiers = [
        CurriculumTier.TIER1_SINGLE_CLAUSE,
        CurriculumTier.TIER2_MULTI_CRITERIA,
        CurriculumTier.TIER3_AMENDED_POLICY,
        CurriculumTier.TIER4_MISSING_EVIDENCE_ESCALATION,
    ]
    counts = {t: per_tier + (1 if i < remainder else 0) for i, t in enumerate(tiers)}

    cases: list[PolicyCase] = []
    case_counter = 1
    for tier in tiers:
        n_tier = counts[tier]
        for j in range(n_tier):
            tmpl = DOMAIN_TEMPLATES[(case_counter + j) % len(DOMAIN_TEMPLATES)]
            approve = (j % 2) == 0
            if tier == CurriculumTier.TIER1_SINGLE_CLAUSE:
                case = _build_tier1_case(rng, case_counter, split, tmpl, approve=approve)
            elif tier == CurriculumTier.TIER2_MULTI_CRITERIA:
                case = _build_tier2_case(rng, case_counter, split, tmpl, approve=approve)
            elif tier == CurriculumTier.TIER3_AMENDED_POLICY:
                case = _build_tier3_case(rng, case_counter, split, tmpl, approve=approve)
            else:
                case = _build_tier4_case(rng, case_counter, split, tmpl)
            cases.append(case)
            case_counter += 1

    # Verify zero PHI across entire generated dataset
    assert_zero_phi(cases)
    return cases


def generate_datasets(
    output_dir: str | Path = "data",
    n_train: int = 600,
    n_eval: int = 200,
    train_seed: int = 202601,
    eval_seed: int = 202699,
) -> tuple[Path, Path]:
    """Generate and persist both training (600) and held-out evaluation (200) JSONL splits."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_cases = generate_split(split="train", total_cases=n_train, seed=train_seed)
    eval_cases = generate_split(split="eval", total_cases=n_eval, seed=eval_seed)

    train_file = out_path / f"policy_criteria_train_{n_train}.jsonl"
    eval_file = out_path / f"policy_criteria_eval_{n_eval}.jsonl"

    save_cases_jsonl(train_cases, train_file)
    save_cases_jsonl(eval_cases, eval_file)
    return train_file, eval_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate reproducible synthetic policy criteria train (600) & eval (200) JSONL splits."
    )
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--n-train", type=int, default=600)
    parser.add_argument("--n-eval", type=int, default=200)
    parser.add_argument("--train-seed", type=int, default=202601)
    parser.add_argument("--eval-seed", type=int, default=202699)
    args = parser.parse_args()

    train_path, eval_path = generate_datasets(
        output_dir=args.output_dir,
        n_train=args.n_train,
        n_eval=args.n_eval,
        train_seed=args.train_seed,
        eval_seed=args.eval_seed,
    )
    print(f"Generated {args.n_train} training cases -> {train_path}")
    print(f"Generated {args.n_eval} held-out eval cases -> {eval_path}")


if __name__ == "__main__":
    main()
