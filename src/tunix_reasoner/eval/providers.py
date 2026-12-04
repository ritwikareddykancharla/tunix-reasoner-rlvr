"""Production Frontier LLM provider adapters (Anthropic/OpenAI/Gemini) + deterministic offline simulator."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx
import numpy as np

from tunix_reasoner.data.dataset import format_policy_prompt
from tunix_reasoner.data.schema import PolicyCase
from tunix_reasoner.rewards.composite import estimate_token_count
from tunix_reasoner.training.policy_engine import render_completion_from_actions


@dataclass(frozen=True)
class ProviderCostProfile:
    """Published token pricing and inference latency profile."""

    name: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    base_latency_ms: float
    ms_per_output_token: float
    live_api: bool = False

    def estimate_cost_per_1k(self, mean_input_tokens: float, mean_output_tokens: float) -> float:
        usd_per_call = (
            (mean_input_tokens / 1_000_000.0) * self.input_usd_per_1m
            + (mean_output_tokens / 1_000_000.0) * self.output_usd_per_1m
        )
        return round(usd_per_call * 1000.0, 4)

    def estimate_latency_ms(self, mean_output_tokens: float) -> float:
        return round(self.base_latency_ms + mean_output_tokens * self.ms_per_output_token, 2)


# Self-hosted Gemma 2 2B on 1x NVIDIA L4 / TPU v5e-1 (~$0.85/hr @ ~20 dec/s with vLLM/JetStream)
GEMMA2_2B_PROFILE = ProviderCostProfile(
    name="gemma-2-2b-it-selfhosted-l4",
    input_usd_per_1m=0.06,
    output_usd_per_1m=0.14,
    base_latency_ms=14.0,
    ms_per_output_token=0.15,
    live_api=False,
)

# Self-hosted Gemma 3 1B on 1x L4 / TPU v5e-1
GEMMA3_1B_PROFILE = ProviderCostProfile(
    name="gemma-3-1b-it-selfhosted-l4",
    input_usd_per_1m=0.035,
    output_usd_per_1m=0.08,
    base_latency_ms=9.5,
    ms_per_output_token=0.10,
    live_api=False,
)

# Frontier API reference (e.g. Claude Sonnet / GPT-4o class: $3/1M in, $15/1M out, ~820ms p50)
FRONTIER_REFERENCE_PROFILE = ProviderCostProfile(
    name="frontier-llm-sonnet-4-reference",
    input_usd_per_1m=3.00,
    output_usd_per_1m=15.00,
    base_latency_ms=340.0,
    ms_per_output_token=2.20,
    live_api=False,
)


class FrontierLLMProvider:
    """Frontier LLM evaluator using live Anthropic/OpenAI/Gemini APIs when credentials exist,
    with deterministic calibrated offline simulation otherwise.
    """

    def __init__(self, use_live_if_configured: bool = True, seed: int = 9001) -> None:
        self._rng = np.random.default_rng(seed)
        self._anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self._openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self._gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self._live_provider: str | None = None

        if use_live_if_configured:
            if self._anthropic_key:
                self._live_provider = "anthropic"
            elif self._openai_key:
                self._live_provider = "openai"
            elif self._gemini_key:
                self._live_provider = "gemini"

        self.cost_profile = ProviderCostProfile(
            name=(
                f"frontier-live-{self._live_provider}"
                if self._live_provider
                else FRONTIER_REFERENCE_PROFILE.name
            ),
            input_usd_per_1m=FRONTIER_REFERENCE_PROFILE.input_usd_per_1m,
            output_usd_per_1m=FRONTIER_REFERENCE_PROFILE.output_usd_per_1m,
            base_latency_ms=FRONTIER_REFERENCE_PROFILE.base_latency_ms,
            ms_per_output_token=FRONTIER_REFERENCE_PROFILE.ms_per_output_token,
            live_api=self._live_provider is not None,
        )

    @property
    def is_live(self) -> bool:
        return self._live_provider is not None

    def generate(self, case: PolicyCase) -> tuple[str, float, int]:
        """Generate structured JSON adjudication for `case`.

        Returns:
            (completion_text, latency_ms, prompt_tokens)
        """
        prompt = format_policy_prompt(case)
        prompt_tokens = estimate_token_count(prompt)

        if self._live_provider == "anthropic":
            return self._call_anthropic(prompt, prompt_tokens)
        if self._live_provider == "openai":
            return self._call_openai(prompt, prompt_tokens)
        if self._live_provider == "gemini":
            return self._call_gemini(prompt, prompt_tokens)

        return self._simulate_frontier(case, prompt_tokens)

    def _simulate_frontier(self, case: PolicyCase, prompt_tokens: int) -> tuple[str, float, int]:
        """Deterministic calibrated Frontier LLM reference (~94-96% accuracy, ~820ms, ~$4.50/1k)."""
        r = self._rng
        labels = {
            "schema_mode": "strict_json" if r.random() < 0.99 else "partial_json",
            "citation_mode": (
                "verbatim_grounded"
                if r.random() < 0.95
                else ("paraphrased_span" if r.random() < 0.85 else "hallucinated_clause")
            ),
            "amendment_mode": "respect_amendment" if r.random() < 0.94 else "ignore_amendment",
            "evidence_policy": (
                "escalate_on_missing"
                if r.random() < 0.94
                else ("deny_on_missing" if r.random() < 0.65 else "approve_on_missing")
            ),
            "multi_criteria_reasoning": (
                "strict_conjunction" if r.random() < 0.96 else "heuristic_shortcut"
            ),
            "confidence_head": "calibrated" if r.random() < 0.90 else "overconfident",
            "verbosity_mode": "balanced" if r.random() < 0.82 else "concise",
        }
        completion = render_completion_from_actions(case, labels, r)
        out_tokens = estimate_token_count(completion)
        latency_ms = self.cost_profile.estimate_latency_ms(out_tokens) + float(r.normal(0.0, 18.0))
        return completion, max(250.0, round(latency_ms, 2)), prompt_tokens

    def _call_anthropic(self, prompt: str, prompt_tokens: int) -> tuple[str, float, int]:
        t0 = time.perf_counter()
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self._anthropic_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
                "max_tokens": 512,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = "".join(
            block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
        )
        return text, round(latency_ms, 2), prompt_tokens

    def _call_openai(self, prompt: str, prompt_tokens: int) -> tuple[str, float, int]:
        t0 = time.perf_counter()
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self._openai_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return text, round(latency_ms, 2), prompt_tokens

    def _call_gemini(self, prompt: str, prompt_tokens: int) -> tuple[str, float, int]:
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
        t0 = time.perf_counter()
        resp = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": self._gemini_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return text, round(latency_ms, 2), prompt_tokens
