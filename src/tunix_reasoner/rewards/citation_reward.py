"""Deterministic verbatim clause ID & quote grounding verifier (grounded_citation_reward)."""

from __future__ import annotations

from dataclasses import dataclass

from tunix_reasoner.data.schema import AdjudicationOutput, PolicyCase


@dataclass(frozen=True)
class CitationRewardResult:
    """Exact programmatic grounding diagnostics."""

    score: float
    valid_clause_ids: tuple[str, ...]
    hallucinated_clause_ids: tuple[str, ...]
    grounded_evidence_spans: int
    ungrounded_evidence_spans: int
    ground_truth_clause_recall: float
    cited_superseded_only: bool


def _normalize_ws(text: str) -> str:
    return " ".join(text.strip().split())


def grounded_citation_reward(
    case: PolicyCase,
    parsed: AdjudicationOutput | None,
) -> CitationRewardResult:
    """Deterministically verify that every cited clause ID and evidence quote verbatim-exists in context.

    Penalizes hallucinated clause IDs, fabricated quotes not found verbatim in policy/clinical text,
    and citing superseded clauses while ignoring active amendments.
    """
    if parsed is None:
        return CitationRewardResult(
            score=-1.0,
            valid_clause_ids=(),
            hallucinated_clause_ids=(),
            grounded_evidence_spans=0,
            ungrounded_evidence_spans=0,
            ground_truth_clause_recall=0.0,
            cited_superseded_only=False,
        )

    clause_map = case.clause_map()
    valid_ids_set = set(clause_map.keys())
    superseded_ids = {c.supersedes for c in case.policy_clauses if c.supersedes}

    # Combine cited_clauses + clause_ids referenced inside criteria_evaluations
    all_cited = list(dict.fromkeys([*parsed.cited_clauses, *(e.clause_id for e in parsed.criteria_evaluations)]))
    valid_cited = [cid for cid in all_cited if cid in valid_ids_set]
    hallucinated = [cid for cid in all_cited if cid not in valid_ids_set]

    # Build exact verbatim searchable corpus from provided policy clauses + clinical facts
    policy_corpus = [
        _normalize_ws(c.text) for c in case.policy_clauses
    ]
    fact_corpus = [
        _normalize_ws(f.verbatim_note) for f in case.clinical_facts
    ]
    searchable_corpus = policy_corpus + fact_corpus

    grounded_spans = 0
    ungrounded_spans = 0
    for span in parsed.evidence_spans:
        norm_span = _normalize_ws(span)
        if len(norm_span) >= 12 and any(norm_span in doc for doc in searchable_corpus):
            grounded_spans += 1
        else:
            ungrounded_spans += 1

    gt_set = set(case.ground_truth_clauses)
    valid_set = set(valid_cited)
    gt_recall = len(gt_set & valid_set) / max(len(gt_set), 1)

    cited_superseded_only = False
    if case.amendment_active:
        active_amend_ids = {c.clause_id for c in case.policy_clauses if c.supersedes}
        if (valid_set & superseded_ids) and not (valid_set & active_amend_ids):
            cited_superseded_only = True

    # Deterministic composite citation score in [-1.0, +1.0]
    clause_precision = len(valid_cited) / max(len(all_cited), 1)
    span_precision = grounded_spans / max(grounded_spans + ungrounded_spans, 1)

    score = 0.40 * clause_precision + 0.35 * span_precision + 0.25 * gt_recall
    # Explicit strict hallucination penalties
    if hallucinated:
        score -= min(0.85, 0.45 * len(hallucinated))
    if ungrounded_spans > 0:
        score -= min(0.50, 0.25 * ungrounded_spans)
    if cited_superseded_only:
        score -= 0.40

    score = max(-1.0, min(1.0, round(score, 4)))
    return CitationRewardResult(
        score=score,
        valid_clause_ids=tuple(valid_cited),
        hallucinated_clause_ids=tuple(hallucinated),
        grounded_evidence_spans=grounded_spans,
        ungrounded_evidence_spans=ungrounded_spans,
        ground_truth_clause_recall=round(gt_recall, 4),
        cited_superseded_only=cited_superseded_only,
    )
