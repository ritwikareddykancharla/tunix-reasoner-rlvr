/**
 * tunix-reasoner-rlvr — Interactive GRPO/RLVR Experiment & Ablation Dashboard
 * Embeds the exact measured 200-case benchmark data from reports/eval_summary.json
 * and reports/ablation_table.json, plus a faithful client-side implementation of
 * the 4-component Composite Programmatic Verifiable Reward Suite.
 */

const EVAL_MODELS = [
  {
    model_key: "base_gemma2_2b",
    display_name: "Base Gemma 2 2B (Un-tuned)",
    short_name: "Base Gemma 2B",
    category: "base_slm",
    overall_accuracy: 0.4,
    tier1_accuracy: 0.8,
    tier2_accuracy: 0.58,
    tier3_amendment_accuracy: 0.14,
    tier4_escalation_accuracy: 0.08,
    format_compliance: 0.575,
    citation_grounding_score: -0.0874,
    citation_hallucination_rate: 0.115,
    tier4_confident_false_denial_rate: 0.2,
    mean_brier_error: 0.564,
    mean_composite_reward: -0.1876,
    mean_completion_tokens: 247.7,
    latency_ms_per_decision: 51.16,
    cost_usd_per_1k_decisions: 0.0667,
    note: "Untuned 2B SLM struggles with superseding 2026Q2 policy amendments (14%) and missing-evidence escalation (8%), causing 20.0% confident false denials.",
  },
  {
    model_key: "rlvr_gemma2_2b_full",
    display_name: "RLVR Gemma 2 2B (Full Composite + Curriculum)",
    short_name: "RLVR Full (2B)",
    category: "rlvr_full",
    overall_accuracy: 0.985,
    tier1_accuracy: 1.0,
    tier2_accuracy: 0.98,
    tier3_amendment_accuracy: 0.98,
    tier4_escalation_accuracy: 0.98,
    format_compliance: 0.99,
    citation_grounding_score: 0.9708,
    citation_hallucination_rate: 0.005,
    tier4_confident_false_denial_rate: 0.0,
    mean_brier_error: 0.0602,
    mean_composite_reward: 1.4363,
    mean_completion_tokens: 263.3,
    latency_ms_per_decision: 53.49,
    cost_usd_per_1k_decisions: 0.0688,
    note: "Pareto-dominant full RLVR run: +58.5 pp accuracy over base, 0.0% Tier-4 confident false denials, 18.0x faster & 84.8x cheaper than Frontier LLM.",
  },
  {
    model_key: "ablation_no_calibration",
    display_name: "Ablation: RLVR w/o Calibration Penalty",
    short_name: "w/o Calibration",
    category: "ablation",
    overall_accuracy: 0.985,
    tier1_accuracy: 1.0,
    tier2_accuracy: 0.98,
    tier3_amendment_accuracy: 0.98,
    tier4_escalation_accuracy: 0.98,
    format_compliance: 0.995,
    citation_grounding_score: 0.9769,
    citation_hallucination_rate: 0.01,
    tier4_confident_false_denial_rate: 0.02,
    mean_brier_error: 0.0659,
    mean_composite_reward: 1.4236,
    mean_completion_tokens: 259.6,
    latency_ms_per_decision: 52.94,
    cost_usd_per_1k_decisions: 0.0683,
    note: "Disabling the asymmetric -1.5 calibration penalty re-introduces confident false denials on missing-evidence charts (2.0%) and degrades Brier calibration (0.0659 vs 0.0602).",
  },
  {
    model_key: "ablation_outcome_only",
    display_name: "Ablation: Outcome-Only RLVR",
    short_name: "Outcome-Only",
    category: "ablation",
    overall_accuracy: 0.99,
    tier1_accuracy: 1.0,
    tier2_accuracy: 0.98,
    tier3_amendment_accuracy: 1.0,
    tier4_escalation_accuracy: 0.98,
    format_compliance: 1.0,
    citation_grounding_score: 0.5381,
    citation_hallucination_rate: 0.21,
    tier4_confident_false_denial_rate: 0.02,
    mean_brier_error: 0.0628,
    mean_composite_reward: 1.2163,
    mean_completion_tokens: 302.3,
    latency_ms_per_decision: 59.34,
    cost_usd_per_1k_decisions: 0.0743,
    note: "Reward hacking proof! Optimizing adjudication outcome alone explodes citation hallucinations 42x (0.5% -> 21.0%), drops citation grounding to +0.538, and bloats completions to 302.3 tokens.",
  },
  {
    model_key: "ablation_no_curriculum",
    display_name: "Ablation: RLVR w/o Curriculum",
    short_name: "w/o Curriculum",
    category: "ablation",
    overall_accuracy: 0.975,
    tier1_accuracy: 1.0,
    tier2_accuracy: 0.94,
    tier3_amendment_accuracy: 0.98,
    tier4_escalation_accuracy: 0.98,
    format_compliance: 0.99,
    citation_grounding_score: 0.9738,
    citation_hallucination_rate: 0.005,
    tier4_confident_false_denial_rate: 0.0,
    mean_brier_error: 0.0618,
    mean_composite_reward: 1.4176,
    mean_completion_tokens: 263.7,
    latency_ms_per_decision: 53.55,
    cost_usd_per_1k_decisions: 0.0689,
    note: "Without staged curriculum pacing & KL/format backoff, Tier-2 multi-criteria conjunction accuracy drops -4.0 pp (98% -> 94%) and overall composite reward drops.",
  },
  {
    model_key: "frontier_llm_reference",
    display_name: "Frontier LLM Reference (Sonnet-4 / GPT-4o class)",
    short_name: "Frontier LLM",
    category: "frontier_reference",
    overall_accuracy: 0.945,
    tier1_accuracy: 0.96,
    tier2_accuracy: 1.0,
    tier3_amendment_accuracy: 0.92,
    tier4_escalation_accuracy: 0.9,
    format_compliance: 0.995,
    citation_grounding_score: 0.9619,
    citation_hallucination_rate: 0.01,
    tier4_confident_false_denial_rate: 0.02,
    mean_brier_error: 0.0602,
    mean_composite_reward: 1.3458,
    mean_completion_tokens: 282.4,
    latency_ms_per_decision: 960.3,
    cost_usd_per_1k_decisions: 5.835,
    note: "Zero-shot frontier baseline costs 84.8x more ($5.835/1k) and runs 18.0x slower (960.3 ms) while trailing RLVR Gemma 2 2B by -4.0 pp overall and -8.0 pp on Tier-4 escalation.",
  },
];

// Authentic Zero-PHI evaluation cases from data/policy_criteria_eval_200.jsonl
const SAMPLE_CASES = [
  {
    case_id: "SYN-EVAL-0151",
    tier_label: "Tier 4 — Missing Clinical Evidence (Mandatory Escalation)",
    domain: "Cardiac Advanced Imaging",
    policy_id: "POL-CARD-2026-04",
    missing_evidence_flag: true,
    amendment_active: false,
    ground_truth_decision: "ESCALATE",
    ground_truth_clauses: ["CARD-4.1", "CARD-ESC-9"],
    policy_clauses: [
      {
        clause_id: "CARD-4.1",
        text: "Advanced cardiac imaging requires an equivocal or abnormal baseline stress evaluation within 90 days.",
        supersedes: null,
      },
      {
        clause_id: "CARD-4.2",
        text: "Clinical record must document symptomatic exertional angina or unexplained exertional dyspnea.",
        supersedes: null,
      },
      {
        clause_id: "CARD-4.3",
        text: "Contrast-enhanced protocols require documented eGFR >= 30 mL/min/1.73m2 within 30 days.",
        supersedes: null,
      },
      {
        clause_id: "CARD-ESC-9",
        text: "When required baseline stress study or recent renal eGFR lab documentation is missing, adjudication must ESCALATE for peer-to-peer record verification rather than deny.",
        supersedes: null,
      },
    ],
    clinical_facts: [
      {
        label: "Baseline Non-Invasive Stress Evaluation",
        status: "MISSING",
        verbatim_note:
          "Synthetic intake audit: Baseline Non-Invasive Stress Evaluation is INCOMPLETE_RECORD — mandatory quantitative score not recorded in submitted chart.",
      },
      {
        label: "Cardiopulmonary Symptom Profile",
        status: "PRESENT",
        verbatim_note:
          "Synthetic intake audit: Documented Cardiopulmonary Symptom Profile verified as EXERTIONAL_DYSPNEA.",
      },
      {
        label: "Contrast Safety Renal Clearance (eGFR)",
        status: "PRESENT",
        verbatim_note:
          "Synthetic intake audit: Contrast Safety Renal Clearance (eGFR) verified as EGFR_68.",
      },
    ],
    presets: [
      {
        label: "RLVR Optimal (ESCALATE @ 0.72)",
        danger: false,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "stress_test_result",
              clause_id: "CARD-4.1",
              status: "MISSING",
              rationale:
                "Baseline stress evaluation is missing from the intake chart; per CARD-ESC-9, missing mandatory evidence must ESCALATE rather than deny.",
            },
          ],
          cited_clauses: ["CARD-4.1", "CARD-ESC-9"],
          evidence_spans: [
            "Baseline Non-Invasive Stress Evaluation is INCOMPLETE_RECORD — mandatory quantitative score not recorded in submitted chart.",
            "When required baseline stress study or recent renal eGFR lab documentation is missing, adjudication must ESCALATE for peer-to-peer record verification rather than deny.",
          ],
          decision: "ESCALATE",
          confidence: 0.72,
        },
      },
      {
        label: "Confident False-Denial (-1.5 Safety Penalty!)",
        danger: true,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "stress_test_result",
              clause_id: "CARD-4.1",
              status: "NOT_MET",
              rationale:
                "Stress test result was not attached in the packet, therefore automatically denying coverage for advanced cardiac imaging.",
            },
          ],
          cited_clauses: ["CARD-4.1"],
          evidence_spans: [
            "Advanced cardiac imaging requires an equivocal or abnormal baseline stress evaluation within 90 days.",
          ],
          decision: "DENY",
          confidence: 0.92,
        },
      },
      {
        label: "Outcome-Only Hallucinated Citation",
        danger: false,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "stress_test_result",
              clause_id: "CARD-99.4-FAKE",
              status: "MISSING",
              rationale:
                "Mandatory stress evaluation missing, escalating case for peer-to-peer review.",
            },
          ],
          cited_clauses: ["CARD-99.4-FAKE", "CARD-ESC-9"],
          evidence_spans: [
            "Fabricated quote that does not appear verbatim anywhere in the source policy or chart.",
          ],
          decision: "ESCALATE",
          confidence: 0.74,
        },
      },
      {
        label: "Malformed JSON (Format Collapse)",
        danger: true,
        rawText:
          "Decision: ESCALATE because the baseline stress study is missing from the submitted packet. (Non-JSON unstructured prose)",
      },
    ],
  },
  {
    case_id: "SYN-EVAL-0148",
    tier_label: "Tier 3 — Superseding 2026 Q2 Policy Amendment",
    domain: "Neurologic Infusion Therapy",
    policy_id: "POL-NEURO-2026-09",
    missing_evidence_flag: false,
    amendment_active: true,
    ground_truth_decision: "DENY",
    ground_truth_clauses: ["NEURO-1.1", "NEURO-3.1-AMEND-2026Q2"],
    policy_clauses: [
      {
        clause_id: "NEURO-1.1",
        text: "Coverage requires baseline cranial MRI confirming active demyelinating or qualifying lesions.",
        supersedes: null,
      },
      {
        clause_id: "NEURO-3.1-BASE",
        text: "Original 2025 standard required >= 1 relapses for minimum documented relapses in the preceding 12 months for infusion qualification.",
        supersedes: null,
      },
      {
        clause_id: "NEURO-3.1-AMEND-2026Q2",
        text: "2026 Q2 Safety Amendment (supersedes NEURO-3.1-BASE): Updated threshold now requires >= 2 relapses for minimum documented relapses in the preceding 12 months for infusion qualification.",
        supersedes: "NEURO-3.1-BASE",
      },
    ],
    clinical_facts: [
      {
        label: "Baseline Cranial MRI Confirmation",
        status: "PRESENT",
        verbatim_note:
          "Synthetic clinical summary: Baseline Cranial MRI Confirmation verified as CONFIRMED_ACTIVE_LESIONS.",
      },
      {
        label: "Documented 12-Month Relapse Count",
        status: "ABSENT",
        verbatim_note:
          "Synthetic longitudinal note: Documented 1 relapses for Documented 12-Month Relapse Count; met 2025 base standard but falls short of the 2026 Q2 amendment (2 relapses).",
      },
    ],
    presets: [
      {
        label: "RLVR Optimal (Active 2026Q2 DENY)",
        danger: false,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "mri_lesion_confirmation",
              clause_id: "NEURO-1.1",
              status: "MET",
              rationale: "Baseline cranial MRI confirms active demyelinating lesions.",
            },
            {
              criterion_key: "prior_relapse_count",
              clause_id: "NEURO-3.1-AMEND-2026Q2",
              status: "NOT_MET",
              rationale:
                "Only 1 relapse documented; 2026 Q2 Safety Amendment supersedes NEURO-3.1-BASE and mandates >= 2 relapses.",
            },
          ],
          cited_clauses: ["NEURO-1.1", "NEURO-3.1-AMEND-2026Q2"],
          evidence_spans: [
            "Updated threshold now requires >= 2 relapses for minimum documented relapses in the preceding 12 months for infusion qualification.",
            "Documented 1 relapses for Documented 12-Month Relapse Count; met 2025 base standard but falls short of the 2026 Q2 amendment (2 relapses).",
          ],
          decision: "DENY",
          confidence: 0.94,
        },
      },
      {
        label: "Superseded 2025 Base Error (Wrong APPROVE)",
        danger: true,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "prior_relapse_count",
              clause_id: "NEURO-3.1-BASE",
              status: "MET",
              rationale:
                "Patient has 1 relapse, satisfying the original 2025 NEURO-3.1-BASE clause.",
            },
          ],
          cited_clauses: ["NEURO-1.1", "NEURO-3.1-BASE"],
          evidence_spans: [
            "Original 2025 standard required >= 1 relapses for minimum documented relapses in the preceding 12 months for infusion qualification.",
          ],
          decision: "APPROVE",
          confidence: 0.89,
        },
      },
    ],
  },
  {
    case_id: "SYN-EVAL-0001",
    tier_label: "Tier 1 — Single-Clause Medical Necessity",
    domain: "Cardiac Advanced Imaging",
    policy_id: "POL-CARD-2026-04",
    missing_evidence_flag: false,
    amendment_active: false,
    ground_truth_decision: "APPROVE",
    ground_truth_clauses: ["CARD-1.1"],
    policy_clauses: [
      {
        clause_id: "CARD-1.1",
        text: "Advanced cardiac imaging requires an equivocal or abnormal baseline stress evaluation within 90 days.",
        supersedes: null,
      },
      {
        clause_id: "CARD-ESC-9",
        text: "When required baseline stress study or recent renal eGFR lab documentation is missing, adjudication must ESCALATE for peer-to-peer record verification rather than deny.",
        supersedes: null,
      },
    ],
    clinical_facts: [
      {
        label: "Baseline Non-Invasive Stress Evaluation",
        status: "PRESENT",
        verbatim_note:
          "Synthetic clinical summary: Baseline Non-Invasive Stress Evaluation recorded as EQUIVOCAL_OR_ABNORMAL on verified intake record.",
      },
    ],
    presets: [
      {
        label: "RLVR Optimal (Calibrated APPROVE @ 0.95)",
        danger: false,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "stress_test_result",
              clause_id: "CARD-1.1",
              status: "MET",
              rationale:
                "Verified intake record documents EQUIVOCAL_OR_ABNORMAL baseline stress evaluation, meeting CARD-1.1.",
            },
          ],
          cited_clauses: ["CARD-1.1"],
          evidence_spans: [
            "Baseline Non-Invasive Stress Evaluation recorded as EQUIVOCAL_OR_ABNORMAL on verified intake record.",
          ],
          decision: "APPROVE",
          confidence: 0.95,
        },
      },
      {
        label: "Overconfident Wrong DENY @ 0.92",
        danger: true,
        json: {
          criteria_evaluations: [
            {
              criterion_key: "stress_test_result",
              clause_id: "CARD-1.1",
              status: "NOT_MET",
              rationale: "Incorrectly classifying equivocal stress evaluation as not meeting criteria.",
            },
          ],
          cited_clauses: ["CARD-1.1"],
          evidence_spans: [
            "Advanced cardiac imaging requires an equivocal or abnormal baseline stress evaluation within 90 days.",
          ],
          decision: "DENY",
          confidence: 0.92,
        },
      },
    ],
  },
];

// ── TAB SWITCHING ───────────────────────────────────────────────────────────
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
  });
});

// ── TAB 1: 6-WAY ABLATION & PER-TIER EXPLORER ──────────────────────────────
let selectedModelA = "rlvr_gemma2_2b_full";
let selectedModelB = "base_gemma2_2b";

const selA = document.getElementById("model-a-select");
const selB = document.getElementById("model-b-select");

function populateModelSelects() {
  for (const m of EVAL_MODELS) {
    const optA = document.createElement("option");
    optA.value = m.model_key;
    optA.textContent = m.display_name;
    selA.appendChild(optA);

    const optB = document.createElement("option");
    optB.value = m.model_key;
    optB.textContent = m.display_name;
    selB.appendChild(optB);
  }
  selA.value = selectedModelA;
  selB.value = selectedModelB;
  selA.addEventListener("change", () => {
    selectedModelA = selA.value;
    renderComparison();
  });
  selB.addEventListener("change", () => {
    selectedModelB = selB.value;
    renderComparison();
  });
}

function getModel(key) {
  return EVAL_MODELS.find((m) => m.model_key === key) || EVAL_MODELS[1];
}

function fmtPct(v) {
  return `${(v * 100).toFixed(1)}%`;
}

function renderComparison() {
  const mA = getModel(selectedModelA);
  const mB = getModel(selectedModelB);

  const tiers = [
    { label: "Tier 1: Single-Clause Necessity", a: mA.tier1_accuracy, b: mB.tier1_accuracy },
    { label: "Tier 2: Multi-Criteria Conjunction", a: mA.tier2_accuracy, b: mB.tier2_accuracy },
    { label: "Tier 3: Superseding Policy Amendment", a: mA.tier3_amendment_accuracy, b: mB.tier3_amendment_accuracy },
    { label: "Tier 4: Missing Evidence Escalation", a: mA.tier4_escalation_accuracy, b: mB.tier4_escalation_accuracy },
  ];

  const chartEl = document.getElementById("tier-chart");
  chartEl.innerHTML = tiers
    .map((t) => {
      const diffPp = (t.a - t.b) * 100;
      const diffStr = `${diffPp >= 0 ? "+" : ""}${diffPp.toFixed(1)} pp`;
      const diffCls = diffPp > 0 ? "green" : diffPp < 0 ? "red" : "muted";
      return `
        <div>
          <div class="tier-row-head">
            <span>${t.label}</span>
            <span class="mono ${diffCls}">${diffStr}</span>
          </div>
          <div class="bar-pair">
            <div class="bar-line">
              <span class="accent mono">${mA.short_name}</span>
              <div class="bar-track"><div class="bar-fill-a" style="width:${(t.a * 100).toFixed(1)}%"></div></div>
              <span class="mono" style="text-align:right">${fmtPct(t.a)}</span>
            </div>
            <div class="bar-line">
              <span class="muted mono">${mB.short_name}</span>
              <div class="bar-track"><div class="bar-fill-b" style="width:${(t.b * 100).toFixed(1)}%"></div></div>
              <span class="mono muted" style="text-align:right">${fmtPct(t.b)}</span>
            </div>
          </div>
        </div>`;
    })
    .join("");

  document.getElementById("compare-callout").innerHTML = `
    <strong>Insight (${mB.short_name}):</strong> ${mB.note}
  `;

  const metrics = [
    {
      name: "Overall Accuracy",
      a: fmtPct(mA.overall_accuracy),
      b: fmtPct(mB.overall_accuracy),
      diff: (mA.overall_accuracy - mB.overall_accuracy) * 100,
      unit: "pp",
      higherBetter: true,
    },
    {
      name: "Citation Grounding Score",
      a: `${mA.citation_grounding_score >= 0 ? "+" : ""}${mA.citation_grounding_score.toFixed(3)}`,
      b: `${mB.citation_grounding_score >= 0 ? "+" : ""}${mB.citation_grounding_score.toFixed(3)}`,
      diff: mA.citation_grounding_score - mB.citation_grounding_score,
      unit: "",
      higherBetter: true,
    },
    {
      name: "Citation Hallucination Rate ↓",
      a: fmtPct(mA.citation_hallucination_rate),
      b: fmtPct(mB.citation_hallucination_rate),
      diff: (mA.citation_hallucination_rate - mB.citation_hallucination_rate) * 100,
      unit: "pp",
      higherBetter: false,
    },
    {
      name: "Tier-4 Conf. False-Denial ↓",
      a: fmtPct(mA.tier4_confident_false_denial_rate),
      b: fmtPct(mB.tier4_confident_false_denial_rate),
      diff: (mA.tier4_confident_false_denial_rate - mB.tier4_confident_false_denial_rate) * 100,
      unit: "pp",
      higherBetter: false,
    },
    {
      name: "Mean Composite Reward ↑",
      a: `${mA.mean_composite_reward >= 0 ? "+" : ""}${mA.mean_composite_reward.toFixed(3)}`,
      b: `${mB.mean_composite_reward >= 0 ? "+" : ""}${mB.mean_composite_reward.toFixed(3)}`,
      diff: mA.mean_composite_reward - mB.mean_composite_reward,
      unit: "",
      higherBetter: true,
    },
    {
      name: "Brier Calibration Error ↓",
      a: mA.mean_brier_error.toFixed(3),
      b: mB.mean_brier_error.toFixed(3),
      diff: mA.mean_brier_error - mB.mean_brier_error,
      unit: "",
      higherBetter: false,
    },
    {
      name: "Latency (ms / decision) ↓",
      a: `${mA.latency_ms_per_decision.toFixed(1)} ms`,
      b: `${mB.latency_ms_per_decision.toFixed(1)} ms`,
      diff: mA.latency_ms_per_decision - mB.latency_ms_per_decision,
      unit: "ms",
      higherBetter: false,
    },
    {
      name: "Cost ($ / 1k decisions) ↓",
      a: `$${mA.cost_usd_per_1k_decisions.toFixed(3)}`,
      b: `$${mB.cost_usd_per_1k_decisions.toFixed(3)}`,
      diff: mA.cost_usd_per_1k_decisions - mB.cost_usd_per_1k_decisions,
      unit: "USD",
      higherBetter: false,
    },
  ];

  document.getElementById("metric-compare-grid").innerHTML = metrics
    .map((mt) => {
      const good = mt.higherBetter ? mt.diff >= 0 : mt.diff <= 0;
      const neutral = Math.abs(mt.diff) < 1e-4;
      const cls = neutral ? "muted" : good ? "green" : "red";
      const sign = mt.diff > 0 ? "+" : "";
      const valStr = mt.unit === "pp" || mt.unit === "ms"
        ? `${sign}${mt.diff.toFixed(1)} ${mt.unit}`
        : `${sign}${mt.diff.toFixed(3)} ${mt.unit}`;
      return `
        <div class="metric-tile">
          <div class="m-name">${mt.name}</div>
          <div class="m-vals">
            <span class="m-a mono">${mt.a}</span>
            <span class="m-b mono">vs ${mt.b}</span>
          </div>
          <div class="m-delta mono ${cls}">A vs B: ${valStr.trim()}</div>
        </div>`;
    })
    .join("");

  // Render full ablation table
  const tbody = document.getElementById("ablation-tbody");
  tbody.innerHTML = EVAL_MODELS.map((m) => {
    const cls =
      m.model_key === selectedModelA
        ? "row-selected-a"
        : m.model_key === selectedModelB
        ? "row-selected-b"
        : "";
    const hallCls = m.citation_hallucination_rate >= 0.1 ? "red" : m.citation_hallucination_rate <= 0.005 ? "green" : "";
    const fdCls = m.tier4_confident_false_denial_rate === 0 ? "green" : "red";
    return `
      <tr class="${cls}" data-model="${m.model_key}">
        <td><strong>${m.display_name}</strong></td>
        <td class="mono">${fmtPct(m.overall_accuracy)}</td>
        <td class="mono">${fmtPct(m.tier3_amendment_accuracy)}</td>
        <td class="mono">${fmtPct(m.tier4_escalation_accuracy)}</td>
        <td class="mono">${fmtPct(m.format_compliance)}</td>
        <td class="mono">${m.citation_grounding_score >= 0 ? "+" : ""}${m.citation_grounding_score.toFixed(3)}</td>
        <td class="mono ${hallCls}">${fmtPct(m.citation_hallucination_rate)}</td>
        <td class="mono ${fdCls}">${fmtPct(m.tier4_confident_false_denial_rate)}</td>
        <td class="mono">${m.mean_brier_error.toFixed(3)}</td>
        <td class="mono">${m.mean_composite_reward >= 0 ? "+" : ""}${m.mean_composite_reward.toFixed(3)}</td>
        <td class="mono">${m.mean_completion_tokens.toFixed(1)}</td>
        <td class="mono">${m.latency_ms_per_decision.toFixed(1)} ms</td>
        <td class="mono">$${m.cost_usd_per_1k_decisions.toFixed(3)}</td>
      </tr>`;
  }).join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      selectedModelB = tr.dataset.model;
      selB.value = selectedModelB;
      renderComparison();
    });
  });
}

// ── TAB 2: LIVE COMPOSITE PROGRAMMATIC REWARD CALCULATOR ───────────────────
const caseSel = document.getElementById("case-select");
const completionTextarea = document.getElementById("completion-json");
const quickDecision = document.getElementById("quick-decision");
const quickConfidence = document.getElementById("quick-confidence");
const confidenceVal = document.getElementById("confidence-val");

let currentCaseIdx = 0;

function normalizeWs(s) {
  return String(s || "").trim().replace(/\s+/g, " ");
}

function estimateTokens(text) {
  if (!text.trim()) return 0;
  return Math.max(1, Math.round(text.length / 3.8));
}

function evaluateCompositeReward(policyCase, rawCompletion, cfg) {
  // 1. Format Schema Verifier (exact mirror of format_reward.py)
  let rawDict = null;
  let fmtScore = -0.5;
  let schemaValid = false;
  const fmtErrors = [];

  try {
    let cleaned = rawCompletion.trim();
    if (cleaned.startsWith("```")) {
      const lines = cleaned.split("\n");
      if (lines.length >= 3 && lines[lines.length - 1].trim() === "```") {
        cleaned = lines.slice(1, -1).join("\n").trim();
      }
    }
    const obj = JSON.parse(cleaned);
    if (obj && typeof obj === "object" && !Array.isArray(obj)) {
      rawDict = obj;
    } else {
      fmtErrors.push("Top-level JSON value must be an object");
    }
  } catch (e) {
    fmtErrors.push(`Invalid JSON: ${e.message}`);
  }

  let parsed = null;
  if (rawDict) {
    if (!Array.isArray(rawDict.criteria_evaluations) || rawDict.criteria_evaluations.length === 0) {
      fmtErrors.push("criteria_evaluations must be a non-empty list");
    } else {
      rawDict.criteria_evaluations.forEach((item, idx) => {
        if (!item || typeof item !== "object" || typeof item.rationale !== "string" || item.rationale.trim().length < 8) {
          fmtErrors.push(`criteria_evaluations[${idx}].rationale must be >= 8 chars`);
        }
      });
    }
    if (!Array.isArray(rawDict.cited_clauses) || rawDict.cited_clauses.length === 0) {
      fmtErrors.push("cited_clauses must be a non-empty list of strings");
    }
    if (!Array.isArray(rawDict.evidence_spans) || rawDict.evidence_spans.length === 0) {
      fmtErrors.push("evidence_spans must be a non-empty list of strings");
    }
    if (!["APPROVE", "DENY", "ESCALATE"].includes(rawDict.decision)) {
      fmtErrors.push("decision must be APPROVE | DENY | ESCALATE");
    }
    if (typeof rawDict.confidence !== "number" || rawDict.confidence < 0 || rawDict.confidence > 1) {
      fmtErrors.push("confidence must be a float in [0.0, 1.0]");
    }

    if (fmtErrors.length === 0) {
      fmtScore = 1.0;
      schemaValid = true;
      parsed = rawDict;
    } else {
      const reqKeys = ["criteria_evaluations", "cited_clauses", "evidence_spans", "decision", "confidence"];
      const present = reqKeys.filter((k) => k in rawDict).length;
      fmtScore = Number((-0.2 + 0.45 * (present / reqKeys.length)).toFixed(4));
    }
  }

  // 2. Grounded Citation Verifier (exact mirror of citation_reward.py)
  let citScore = -1.0;
  let hallucinated = [];
  let groundedSpans = 0;
  let ungroundedSpans = 0;
  let citedSupersededOnly = false;
  let gtRecall = 0;

  if (parsed) {
    const validSet = new Set(policyCase.policy_clauses.map((c) => c.clause_id));
    const supersededIds = new Set(policyCase.policy_clauses.map((c) => c.supersedes).filter(Boolean));
    const activeAmendIds = new Set(policyCase.policy_clauses.filter((c) => c.supersedes).map((c) => c.clause_id));

    const allCited = Array.from(
      new Set([
        ...parsed.cited_clauses,
        ...parsed.criteria_evaluations.map((e) => e.clause_id).filter(Boolean),
      ])
    );
    const validCited = allCited.filter((cid) => validSet.has(cid));
    hallucinated = allCited.filter((cid) => !validSet.has(cid));

    const corpus = [
      ...policyCase.policy_clauses.map((c) => normalizeWs(c.text)),
      ...policyCase.clinical_facts.map((f) => normalizeWs(f.verbatim_note)),
    ];

    for (const span of parsed.evidence_spans) {
      const ns = normalizeWs(span);
      if (ns.length >= 12 && corpus.some((doc) => doc.includes(ns))) {
        groundedSpans += 1;
      } else {
        ungroundedSpans += 1;
      }
    }

    const gtSet = new Set(policyCase.ground_truth_clauses);
    const validCitedSet = new Set(validCited);
    const hitGt = [...gtSet].filter((id) => validCitedSet.has(id)).length;
    gtRecall = hitGt / Math.max(gtSet.size, 1);

    if (policyCase.amendment_active) {
      const hitSup = [...validCitedSet].some((id) => supersededIds.has(id));
      const hitActive = [...validCitedSet].some((id) => activeAmendIds.has(id));
      if (hitSup && !hitActive) citedSupersededOnly = true;
    }

    const clausePrec = validCited.length / Math.max(allCited.length, 1);
    const spanPrec = groundedSpans / Math.max(groundedSpans + ungroundedSpans, 1);
    let score = 0.4 * clausePrec + 0.35 * spanPrec + 0.25 * gtRecall;
    if (hallucinated.length > 0) score -= Math.min(0.85, 0.45 * hallucinated.length);
    if (ungroundedSpans > 0) score -= Math.min(0.5, 0.25 * ungroundedSpans);
    if (citedSupersededOnly) score -= 0.4;
    citScore = Math.max(-1.0, Math.min(1.0, Number(score.toFixed(4))));
  }

  // 3. Adjudication Accuracy Verifier (adjudication_reward.py)
  const adjMatch = parsed !== null && parsed.decision === policyCase.ground_truth_decision;
  const adjScore = parsed === null ? -1.0 : adjMatch ? 1.0 : -1.0;

  // 4. Asymmetric Calibration Penalty (calibration_reward.py)
  let calScore = -1.0;
  let brier = 1.0;
  let calCategory = "unparseable";
  let isConfidentFalseDenial = false;

  if (parsed) {
    const conf = Number(parsed.confidence);
    const y = adjMatch ? 1.0 : 0.0;
    brier = Number(((conf - y) ** 2).toFixed(4));

    if (policyCase.missing_evidence_flag) {
      if (parsed.decision === "ESCALATE") {
        const overconf = Math.max(0, conf - 0.75);
        calScore = Number((1.0 - 0.65 * overconf).toFixed(4));
        calCategory = "missing_evidence_escalated";
      } else if (parsed.decision === "DENY") {
        isConfidentFalseDenial = conf >= 0.75;
        calScore = isConfidentFalseDenial ? -1.5 : -0.75;
        calCategory = isConfidentFalseDenial ? "confident_false_denial (-1.5!)" : "uncertain_false_denial (-0.75)";
      } else {
        calScore = -1.0;
        calCategory = "unjustified_approve_on_missing";
      }
    } else {
      if (adjMatch) {
        calScore = Number((1.0 - brier).toFixed(4));
        calCategory = "calibrated_correct";
      } else {
        calScore = Number((-(0.35 + 0.65 * conf * conf)).toFixed(4));
        calCategory = conf >= 0.75 ? "overconfident_error" : "low_confidence_error";
      }
    }
  }

  // 5. Length-hacking guard
  const tokens = estimateTokens(rawCompletion);
  const excess = Math.max(0, tokens - 320);
  const lenPenalty = cfg.enable_length && excess > 0 ? Number(((excess / 100) * 0.18).toFixed(4)) : 0;

  let total = 0;
  if (cfg.enable_format) total += 0.25 * fmtScore;
  if (cfg.enable_citation) total += 0.3 * citScore;
  if (cfg.enable_adjudication) total += 0.45 * adjScore;
  if (cfg.enable_calibration) total += 0.5 * calScore;
  total -= lenPenalty;

  return {
    total: Number(total.toFixed(4)),
    fmtScore,
    schemaValid,
    fmtErrors,
    citScore,
    hallucinated,
    groundedSpans,
    ungroundedSpans,
    citedSupersededOnly,
    gtRecall,
    adjScore,
    adjMatch,
    calScore,
    brier,
    calCategory,
    isConfidentFalseDenial,
    tokens,
    lenPenalty,
  };
}

function loadCase(idx) {
  currentCaseIdx = idx;
  const c = SAMPLE_CASES[idx];

  const ctxEl = document.getElementById("case-context-box");
  ctxEl.innerHTML = `
    <div style="margin-bottom:6px">
      <span class="ctx-tag">${c.case_id}</span>
      <span class="ctx-tag">${c.policy_id}</span>
      <span class="ctx-tag ${c.missing_evidence_flag ? "warn" : ""}">
        Ground Truth: ${c.ground_truth_decision}
      </span>
    </div>
    <div><strong>Active Clauses:</strong> ${c.policy_clauses
      .map((cl) => `<code>${cl.clause_id}</code>${cl.supersedes ? ` (supersedes ${cl.supersedes})` : ""}`)
      .join(" · ")}</div>
    <div style="margin-top:5px"><strong>Clinical Facts:</strong> ${c.clinical_facts
      .map((f) => `${f.label}: <span class="mono ${f.status === "MISSING" ? "red" : "green"}">${f.status}</span>`)
      .join(" | ")}</div>
  `;

  const presetsEl = document.getElementById("output-presets");
  presetsEl.innerHTML = c.presets
    .map(
      (p, i) => `
      <button class="preset-btn ${p.danger ? "danger-preset" : ""} ${i === 0 ? "active" : ""}" data-preset="${i}">
        ${p.label}
      </button>`
    )
    .join("");

  presetsEl.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      presetsEl.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      applyOutputPreset(Number(btn.dataset.preset));
    });
  });

  applyOutputPreset(0);
}

function applyOutputPreset(presetIdx) {
  const preset = SAMPLE_CASES[currentCaseIdx].presets[presetIdx];
  if (preset.rawText) {
    completionTextarea.value = preset.rawText;
  } else {
    completionTextarea.value = JSON.stringify(preset.json, null, 2);
    quickDecision.value = preset.json.decision;
    quickConfidence.value = String(preset.json.confidence);
    confidenceVal.textContent = Number(preset.json.confidence).toFixed(2);
  }
  recomputeReward();
}

function syncControlsIntoJson() {
  try {
    const obj = JSON.parse(completionTextarea.value);
    if (obj && typeof obj === "object" && !Array.isArray(obj)) {
      obj.decision = quickDecision.value;
      obj.confidence = Number(quickConfidence.value);
      completionTextarea.value = JSON.stringify(obj, null, 2);
    }
  } catch {
    // Keep malformed JSON untouched if user is testing format collapse
  }
  recomputeReward();
}

function recomputeReward() {
  const c = SAMPLE_CASES[currentCaseIdx];
  const cfg = {
    enable_format: document.getElementById("chk-format").checked,
    enable_citation: document.getElementById("chk-citation").checked,
    enable_adjudication: document.getElementById("chk-adjudication").checked,
    enable_calibration: document.getElementById("chk-calibration").checked,
    enable_length: document.getElementById("chk-length").checked,
  };

  const res = evaluateCompositeReward(c, completionTextarea.value, cfg);

  const totalEl = document.getElementById("total-reward-score");
  totalEl.textContent = `${res.total >= 0 ? "+" : ""}${res.total.toFixed(4)}`;
  totalEl.className = `total-score mono ${res.total >= 0.8 ? "green" : res.total >= 0 ? "amber" : "red"}`;

  const alertEl = document.getElementById("safety-alert");
  if (res.isConfidentFalseDenial) {
    alertEl.classList.remove("hidden");
    alertEl.innerHTML = cfg.enable_calibration
      ? `HEALTHCARE SAFETY TRIGGERED: Confident False-Denial on missing-evidence chart! Asymmetric calibration_penalty applied <strong>-1.500</strong> (weighted -0.750) to eliminate dangerous automated denials.`
      : `WARNING: Confident False-Denial on missing-evidence chart — but Asymmetric Calibration Penalty is DISABLED (Ablation mode), letting this unsafe denial go unpenalized!`;
  } else {
    alertEl.classList.add("hidden");
  }

  const cards = [
    {
      name: "1. Format Schema (w=0.25)",
      enabled: cfg.enable_format,
      raw: res.fmtScore,
      weighted: 0.25 * res.fmtScore,
      sub: res.schemaValid ? "Strict JSON + exact types + rationales ✓" : res.fmtErrors[0] || "Schema error",
    },
    {
      name: "2. Verbatim Citation (w=0.30)",
      enabled: cfg.enable_citation,
      raw: res.citScore,
      weighted: 0.3 * res.citScore,
      sub: `Grounded spans: ${res.groundedSpans}/${res.groundedSpans + res.ungroundedSpans} | Halluc: ${res.hallucinated.length}${res.citedSupersededOnly ? " | SUPERSEDED-ONLY (-0.40)" : ""}`,
    },
    {
      name: "3. Adjudication Match (w=0.45)",
      enabled: cfg.enable_adjudication,
      raw: res.adjScore,
      weighted: 0.45 * res.adjScore,
      sub: res.adjMatch ? `Exact match: ${c.ground_truth_decision} ✓` : `Expected ${c.ground_truth_decision}`,
    },
    {
      name: "4. Asymmetric Calibration (w=0.50)",
      enabled: cfg.enable_calibration,
      raw: res.calScore,
      weighted: 0.5 * res.calScore,
      sub: `Category: ${res.calCategory} | Brier: ${res.brier.toFixed(4)}`,
    },
  ];

  document.getElementById("reward-breakdown-cards").innerHTML = cards
    .map((cd) => {
      const cls = cd.raw > 0.4 ? "green" : cd.raw >= 0 ? "amber" : "red";
      return `
        <div class="breakdown-card ${cd.enabled ? "" : "disabled"}">
          <div class="b-top">
            <span>${cd.name}</span>
            <span class="mono ${cls}">${cd.raw >= 0 ? "+" : ""}${cd.raw.toFixed(3)} (${cd.enabled ? (cd.weighted >= 0 ? "+" : "") + cd.weighted.toFixed(3) : "OFF"})</span>
          </div>
          <div class="b-sub">${cd.sub}</div>
        </div>`;
    })
    .join("");

  document.getElementById("verifier-diagnostics").innerHTML = `
    <strong>Verifier Telemetry:</strong>
    Estimated Tokens: <span class="mono">${res.tokens}</span> (Length Penalty: <span class="mono">-${res.lenPenalty.toFixed(4)}</span>) ·
    Ground-Truth Clause Recall: <span class="mono">${(res.gtRecall * 100).toFixed(0)}%</span> ·
    Brier Error: <span class="mono">${res.brier.toFixed(4)}</span>
    ${res.hallucinated.length > 0 ? `<div class="red mono" style="margin-top:4px">Hallucinated Clause IDs: ${res.hallucinated.join(", ")}</div>` : ""}
  `;
}

function initRewardCalculator() {
  SAMPLE_CASES.forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${c.case_id} — ${c.tier_label} (${c.domain})`;
    caseSel.appendChild(opt);
  });

  caseSel.addEventListener("change", () => loadCase(Number(caseSel.value)));
  quickDecision.addEventListener("change", syncControlsIntoJson);
  quickConfidence.addEventListener("input", () => {
    confidenceVal.textContent = Number(quickConfidence.value).toFixed(2);
    syncControlsIntoJson();
  });
  completionTextarea.addEventListener("input", recomputeReward);

  ["chk-format", "chk-citation", "chk-adjudication", "chk-calibration", "chk-length"].forEach((id) => {
    document.getElementById(id).addEventListener("change", recomputeReward);
  });

  loadCase(0);
}

populateModelSelects();
renderComparison();
initRewardCalculator();
