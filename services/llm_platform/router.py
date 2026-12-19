"""3-Tier FinOps CareOps Router with Protocol-Versioned Semantic Cache & PHI Scrubbing.

- Tier 0: Protocol-versioned semantic cache (invalidates immediately on clinical guideline updates)
- Tier 1: On-prem self-hosted Student (SGLang RadixAttention / vLLM V1 + XGrammar + Multi-LoRA)
- Tier 2: Cloud Frontier Teacher (ALWAYS PHI-scrubbed before crossing network boundary)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from services.common.phi import PHIPseudonymizer
from services.llm_platform.serving_client import SelfHostedServingClient
from services.memory_events.bitemporal_kg import embed_clinical_text

_PATIENT_ID_RE = re.compile(r"\b(?:PT|MRN)-\d+\b", re.I)


@dataclass(slots=True)
class RouteDecision:
    tier: Literal["tier0_semantic_cache", "tier1_local_student", "tier2_cloud_teacher"]
    content: str
    cost_usd: float
    ttft_ms: float
    prefix_cache_hit: bool
    phi_tokens_scrubbed: int
    escalated_reason: str | None = None
    provenance: str = "local_deterministic_sim"


class ProtocolVersionedSemanticCache:
    """Bounded vectorized semantic cache partitioned by (protocol_version, task_type)."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.94,
        protocol_version: str = "v2026.1",
        max_entries: int = 10_000,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.protocol_version = protocol_version
        self.max_entries = max_entries
        self._buckets: dict[tuple[str, str], tuple[list[np.ndarray], list[str]]] = {}

    def bump_protocol_version(self, new_version: str) -> None:
        """Instantly invalidates stale guideline answers whenever clinical protocols change."""
        self.protocol_version = new_version

    def lookup(self, task_type: str, query_text: str) -> str | None:
        bucket = self._buckets.get((self.protocol_version, task_type))
        if not bucket or not bucket[0]:
            return None
        vecs, vals = bucket
        q_vec = embed_clinical_text(query_text)
        sims = np.vstack(vecs) @ q_vec
        best_idx = int(np.argmax(sims))
        if float(sims[best_idx]) >= self.similarity_threshold:
            return vals[best_idx]
        return None

    def put(self, task_type: str, query_text: str, response_text: str) -> None:
        key = (self.protocol_version, task_type)
        vecs, vals = self._buckets.setdefault(key, ([], []))
        if len(vecs) >= self.max_entries:
            vecs.pop(0)
            vals.pop(0)
        vecs.append(embed_clinical_text(query_text))
        vals.append(response_text)


class FinOpsCareOpsRouter:
    """Routes clinical-ops requests across Tier 0 / Tier 1 / Tier 2 with strict PHI & cost guards."""

    # Per-1M token pricing estimates ($ USD)
    TIER1_COST_PER_1M_INPUT = 0.12
    TIER1_COST_PER_1M_OUTPUT = 0.20
    TIER2_COST_PER_1M_INPUT = 2.50
    TIER2_COST_PER_1M_OUTPUT = 10.00

    def __init__(
        self,
        *,
        student_client: SelfHostedServingClient | None = None,
        teacher_client: SelfHostedServingClient | None = None,
        semantic_cache: ProtocolVersionedSemanticCache | None = None,
        confidence_escalation_threshold: float = 0.78,
    ) -> None:
        self.student = student_client or SelfHostedServingClient(engine="sglang")
        self.teacher = teacher_client or SelfHostedServingClient(
            engine="cloud_teacher",
            base_url="https://api.deepseek.com/v1",
            api_key="",
            model="deepseek-chat",
            lora_adapter=None,
        )
        self.cache = semantic_cache or ProtocolVersionedSemanticCache()
        self.confidence_threshold = confidence_escalation_threshold
        self.stats = {
            "tier0_hits": 0,
            "tier0_phi_bypassed": 0,
            "tier1_calls": 0,
            "tier2_calls": 0,
            "prefix_cache_hits": 0,
            "total_cost_usd": 0.0,
            "total_phi_scrubbed": 0,
        }

    def _estimate_cost(
        self, tier: int, prompt_tokens: int, completion_tokens: int, cache_hit: bool
    ) -> float:
        discount = 0.25 if cache_hit else 1.0  # KV prefix caching slashes prefill compute ~75%
        if tier == 1:
            return round(
                (
                    prompt_tokens * discount * self.TIER1_COST_PER_1M_INPUT
                    + completion_tokens * self.TIER1_COST_PER_1M_OUTPUT
                )
                / 1_000_000.0,
                6,
            )
        return round(
            (
                prompt_tokens * discount * self.TIER2_COST_PER_1M_INPUT
                + completion_tokens * self.TIER2_COST_PER_1M_OUTPUT
            )
            / 1_000_000.0,
            6,
        )

    async def route(
        self,
        *,
        task_type: str,
        prompt: str,
        complexity: Literal["routine", "complex"] = "routine",
        estimated_student_confidence: float = 0.90,
        known_patient_names: list[str] | None = None,
        json_schema: dict[str, Any] | None = None,
        allow_cache: bool = True,
        patient_scoped: bool = False,
    ) -> RouteDecision:
        # Strict Healthcare Guard: NEVER read or write Tier-0 shared semantic cache for patient-scoped
        # or PHI-containing prompts (prevents cross-patient answer leakage!).
        phi_hits = PHIPseudonymizer().scrub(prompt, known_names=known_patient_names)[1]
        is_patient_specific = (
            patient_scoped
            or bool(known_patient_names)
            or phi_hits > 0
            or bool(_PATIENT_ID_RE.search(prompt))
        )
        can_use_tier0 = allow_cache and complexity == "routine" and (not is_patient_specific)
        if allow_cache and complexity == "routine" and is_patient_specific:
            self.stats["tier0_phi_bypassed"] += 1

        # Tier 0: Protocol-versioned semantic cache (STRICTLY non-PHI clinical guidelines / payer FAQs)
        if can_use_tier0:
            cached = self.cache.lookup(task_type, prompt)
            if cached is not None:
                self.stats["tier0_hits"] += 1
                return RouteDecision(
                    tier="tier0_semantic_cache",
                    content=cached,
                    cost_usd=0.0,
                    ttft_ms=4.5,
                    prefix_cache_hit=True,
                    phi_tokens_scrubbed=0,
                    provenance="semantic_cache",
                )

        # Tier 1: Self-hosted SGLang/vLLM Student (on-prem PHI stays inside trust boundary)
        if complexity == "routine" and estimated_student_confidence >= self.confidence_threshold:
            resp = await self.student.complete(user_suffix=prompt, json_schema=json_schema)
            cost = self._estimate_cost(
                1, resp.prompt_tokens, resp.completion_tokens, resp.prefix_cache_hit
            )
            self.stats["tier1_calls"] += 1
            self.stats["total_cost_usd"] += cost
            if resp.prefix_cache_hit:
                self.stats["prefix_cache_hits"] += 1
            if can_use_tier0:
                self.cache.put(task_type, prompt, resp.content)
            return RouteDecision(
                tier="tier1_local_student",
                content=resp.content,
                cost_usd=cost,
                ttft_ms=resp.ttft_ms,
                prefix_cache_hit=resp.prefix_cache_hit,
                phi_tokens_scrubbed=0,
                provenance=resp.provenance,
            )

        # Tier 2: Escalation to Cloud Frontier Teacher -> MANDATORY HIPAA PHI PSEUDONYMIZATION FIRST!
        scrubber = PHIPseudonymizer()
        scrubbed_prompt, scrubbed_count = scrubber.scrub(prompt, known_names=known_patient_names)
        resp = await self.teacher.complete(user_suffix=scrubbed_prompt, json_schema=json_schema)
        restored = scrubber.restore(resp.content)
        cost = self._estimate_cost(
            2, resp.prompt_tokens, resp.completion_tokens, resp.prefix_cache_hit
        )
        self.stats["tier2_calls"] += 1
        self.stats["total_cost_usd"] += cost
        self.stats["total_phi_scrubbed"] += scrubbed_count

        reason = (
            "complex_multi_morbidity_escalation"
            if complexity == "complex"
            else f"low_student_confidence({estimated_student_confidence:.2f})"
        )
        return RouteDecision(
            tier="tier2_cloud_teacher",
            content=restored,
            cost_usd=cost,
            ttft_ms=resp.ttft_ms,
            prefix_cache_hit=resp.prefix_cache_hit,
            phi_tokens_scrubbed=scrubbed_count,
            escalated_reason=reason,
            provenance=resp.provenance,
        )
