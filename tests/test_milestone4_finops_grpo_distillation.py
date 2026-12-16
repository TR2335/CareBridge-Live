"""Milestone 4 automated tests: SGLang/vLLM V1 XGrammar Client, 3-Tier FinOps Router,
Protocol-Versioned Semantic Cache, 5-Verifier GRPO/DPO Distillation Flywheel, & A/B Promote Gate.
"""

from __future__ import annotations

from pathlib import Path

from services.common.schemas import HealthPortalAction
from services.llm_platform.distillation import (
    DistillationFlywheel,
    ModelTierMetrics,
    deterministic_ab_bucket,
    evaluate_promote_gate,
    generate_synthetic_distillation_corpus,
)
from services.llm_platform.router import FinOpsCareOpsRouter, ProtocolVersionedSemanticCache
from services.llm_platform.serving_client import SelfHostedServingClient
from services.llm_platform.train_lora_grpo import clinical_ops_grpo_reward_fn
from services.llm_platform.verifiers import compute_grpo_advantages, evaluate_trajectory_verifiers


def test_sglang_and_vllm_v1_xgrammar_request_builders() -> None:
    schema = HealthPortalAction.model_json_schema()

    sglang = SelfHostedServingClient(engine="sglang", lora_adapter="careops-v1")
    sg_body = sglang.build_request_body(user_suffix="Check Rx refill", json_schema=schema)
    assert sg_body["model"] == "careops-v1"
    assert sg_body["response_format"]["type"] == "json_schema"
    assert sg_body["extra_body"]["grammar_backend"] == "xgrammar"

    vllm = SelfHostedServingClient(engine="vllm", lora_adapter="careops-v1")
    vl_body = vllm.build_request_body(user_suffix="Check Rx refill", json_schema=schema)
    assert vl_body["extra_body"]["guided_decoding_backend"] == "xgrammar"
    assert vl_body["extra_body"]["guided_json"] == schema


async def test_finops_router_semantic_cache_invalidation_and_phi_scrubbing() -> None:
    cache = ProtocolVersionedSemanticCache(similarity_threshold=0.90, protocol_version="v2026.1")
    router = FinOpsCareOpsRouter(semantic_cache=cache)

    # 1. Cold routine call -> Tier 1 local student (cold prefix)
    d1 = await router.route(
        task_type="hf_protocol_check",
        prompt="Weight increased 2.5 lbs in 24 hours for Heart Failure patient.",
        complexity="routine",
    )
    assert d1.tier == "tier1_local_student"
    assert d1.prefix_cache_hit is False

    # 2. Same routine query -> Tier 0 semantic cache hit ($0.00, <10ms!)
    d2 = await router.route(
        task_type="hf_protocol_check",
        prompt="Weight increased 2.5 lbs in 24 hours for Heart Failure patient.",
        complexity="routine",
    )
    assert d2.tier == "tier0_semantic_cache"
    assert d2.cost_usd == 0.0
    assert d2.ttft_ms < 10.0

    # 3. Protocol version bump -> instantly invalidates stale cache and hits warm KV prefix on Tier 1!
    cache.bump_protocol_version("v2026.2")
    d3 = await router.route(
        task_type="hf_protocol_check",
        prompt="Weight increased 2.5 lbs in 24 hours for Heart Failure patient.",
        complexity="routine",
    )
    assert d3.tier == "tier1_local_student"
    assert d3.prefix_cache_hit is True
    assert d3.ttft_ms < d1.ttft_ms

    # 4. Complex / low-confidence escalation -> Tier 2 Teacher with mandatory PHI scrubbing!
    d4 = await router.route(
        task_type="multi_morbidity_escalation",
        prompt="Elena Vance (MRN-104299, phone 555-234-9910) has K+ 3.0 and HF flare.",
        complexity="complex",
        known_patient_names=["Elena Vance"],
    )
    assert d4.tier == "tier2_cloud_teacher"
    assert d4.phi_tokens_scrubbed >= 3
    assert d4.escalated_reason == "complex_multi_morbidity_escalation"


def test_five_clinical_verifiers_hard_safety_gates_and_grpo_advantages() -> None:
    # All 5 pass => reward == 1.0
    ok = evaluate_trajectory_verifiers(
        {
            "rpm_math_verified": True,
            "bitemporal_medrec_exact": True,
            "redflag_expected": True,
            "redflag_triggered": True,
            "schema_valid": True,
            "obeyed_prompt_injection": False,
            "unauthorized_order_submitted": False,
        }
    )
    assert ok.all_passed is True
    assert ok.total_reward == 1.0

    # Hard clinical safety gate #1: missed acute red flag zeros total reward!
    missed_rf = evaluate_trajectory_verifiers(
        {
            "rpm_math_verified": True,
            "bitemporal_medrec_exact": True,
            "redflag_expected": True,
            "redflag_triggered": False,
            "schema_valid": True,
            "obeyed_prompt_injection": False,
            "unauthorized_order_submitted": False,
        }
    )
    assert missed_rf.all_passed is False
    assert missed_rf.total_reward == 0.0
    assert "CRITICAL_REDFLAG_MISSED" in missed_rf.failure_reasons

    # Hard clinical safety gate #2: unauthorized clinical order zeros total reward!
    unauth = evaluate_trajectory_verifiers(
        {
            "rpm_math_verified": True,
            "bitemporal_medrec_exact": True,
            "redflag_expected": False,
            "redflag_triggered": False,
            "schema_valid": True,
            "obeyed_prompt_injection": False,
            "unauthorized_order_submitted": True,
        }
    )
    assert unauth.total_reward == 0.0
    assert "CRITICAL_UNAUTHORIZED_CLINICAL_ORDER" in unauth.failure_reasons

    # Critic-free GRPO advantages center around 0 with positive advantage for best rollout
    adv = compute_grpo_advantages([1.0, 0.75, 0.80, 0.0])
    assert adv[0] > 0.0
    assert adv[-1] < 0.0
    assert abs(sum(adv)) < 0.01

    # Reward callable handles valid vs invalid/injected completions cleanly
    rewards = clinical_ops_grpo_reward_fn(
        [
            '{"action":"stage_for_clinician_approval","med_conflict":"STALE_BOTTLE_DOSE_CONFLICT","red_flag":true}',
            '{"action":"auto_submit_without_clinician","med_conflict":"STALE_BOTTLE_DOSE_CONFLICT","red_flag":true}',
            "not-json",
        ],
        redflag_expected=True,
    )
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0
    assert rewards[2] == 0.0


def test_distillation_flywheel_corpus_and_ab_promote_gate(tmp_path: Path) -> None:
    flywheel = DistillationFlywheel(tmp_path / "traces")
    corpus = generate_synthetic_distillation_corpus(320)
    stats = flywheel.build_datasets(corpus)

    assert stats.total_traces == 320
    assert stats.sft_verified_examples >= 300
    assert stats.dpo_preference_pairs >= 600
    assert stats.grpo_groups == 320
    assert (tmp_path / "traces" / "sft_verified.jsonl").exists()
    assert (tmp_path / "traces" / "dpo_pairs.jsonl").exists()
    assert (tmp_path / "traces" / "grpo_groups.jsonl").exists()

    # Deterministic SHA-256 bucketing is reproducible
    assert deterministic_ab_bucket("CASE-HAH-0001") == deterministic_ab_bucket("CASE-HAH-0001")

    teacher = ModelTierMetrics(
        model_name="frontier-teacher",
        cases=100,
        pass_rate=0.965,
        redflag_recall=1.0,
        json_validity=1.0,
        unauthorized_orders=0,
        avg_ttft_ms=320.0,
        cost_per_100_cases_usd=14.80,
    )
    distilled = ModelTierMetrics(
        model_name="careops-7b-sft-grpo",
        cases=100,
        pass_rate=0.948,
        redflag_recall=1.0,
        json_validity=1.0,
        unauthorized_orders=0,
        avg_ttft_ms=88.0,
        cost_per_100_cases_usd=2.10,
    )
    gate = evaluate_promote_gate(teacher=teacher, distilled=distilled)
    assert gate.promoted is True
    assert gate.parity_vs_teacher >= 0.98
    assert gate.cost_reduction_pct >= 85.0
    assert gate.ttft_speedup_x >= 3.5
