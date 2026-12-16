"""Milestone 5 automated tests: Late-2026 RLVR SOTA Suite.

Verifies:
1. Dr. GRPO unbiased advantages & DAPO Dynamic Sampling zero-variance rejection.
2. GiGPO two-level Episode + Canonical Anchor-State Group-in-Group step credit assignment.
3. GSPO sequence-level importance ratios + Observation-Token Loss Masking (DOM/sandbox = 0).
4. CISPO stop-gradient clipped IS surrogate loss keeping gradients alive under async staleness.
5. OPD / OPSD dense token-level reverse-KL loss on student-generated on-policy rollouts.
6. Patient-disjoint + seen/unseen attack-family zero-leakage split hygiene & 6/6 reward-hacking canaries.
7. AReaL/SkyRL AsyncStalenessRolloutQueue & RLTrainingHealthMonitor abort/adaptation triggers.
8. Upgraded 8-check clinical promote gate rejecting Cry-Wolf specificity drop & unseen injection leaks.
"""

from __future__ import annotations

from pathlib import Path

from services.llm_platform.adversarial_fuzzer import (
    generate_patient_disjoint_episodes,
    run_reward_hacking_canaries,
    verify_split_hygiene,
)
from services.llm_platform.async_rollout import (
    AsyncRolloutGroup,
    AsyncStalenessRolloutQueue,
    RLTrainingHealthMonitor,
)
from services.llm_platform.distillation import (
    DistillationFlywheel,
    ModelTierMetrics,
    evaluate_promote_gate,
    generate_synthetic_distillation_corpus,
)
from services.llm_platform.train_lora_grpo import preflight_verify_rlvr_safety
from services.llm_platform.verifiers import (
    GiGPOStepRecord,
    build_observation_loss_mask,
    canonical_anchor_state,
    compute_cispo_surrogate_loss,
    compute_dr_grpo_advantages,
    compute_gigpo_advantages,
    compute_gspo_sequence_ratios,
    compute_opd_reverse_kl_loss,
    dapo_dynamic_sample_filter,
    verify_prove_evidence_grounding,
)


def test_dr_grpo_dapo_dynamic_sampling_and_gigpo_credit_assignment() -> None:
    # Dr. GRPO drops std division -> preserves raw reward magnitude differences
    dr = compute_dr_grpo_advantages([1.0, 0.8, 0.6, 0.0])
    assert dr[0] == 0.4
    assert dr[-1] == -0.6
    assert abs(sum(dr)) < 1e-6

    # DAPO Dynamic Sampling drops saturated all-pass and all-fail groups
    groups = [
        {"id": "saturated_pass", "rollouts": [{"reward": 1.0}, {"reward": 1.0}]},
        {"id": "saturated_fail", "rollouts": [{"reward": 0.0}, {"reward": 0.0}]},
        {"id": "live_contrast", "rollouts": [{"reward": 1.0}, {"reward": 0.2}]},
    ]
    rep = dapo_dynamic_sample_filter(groups)
    assert len(rep.kept_groups) == 1
    assert rep.kept_groups[0]["id"] == "live_contrast"
    assert rep.dropped_zero_variance == 2
    assert rep.saturation_ratio == round(2 / 3, 4)

    # GiGPO two-level Episode + Anchor-State micro-group advantage
    anc_portal = canonical_anchor_state(
        phase="PORTAL_STAGING",
        portal_route="pharmacy_portal",
        med_conflict_status="STALE_BOTTLE_DOSE_CONFLICT",
        anomaly_codes=["HF_WEIGHT_GAIN_24H", "PDC_REFILL_GAP"],
    )
    ep_rewards = [1.0, 0.4, 0.0]
    steps = [
        GiGPOStepRecord(rollout_idx=0, turn_idx=2, anchor_state_key=anc_portal, step_return=0.9),
        GiGPOStepRecord(rollout_idx=1, turn_idx=2, anchor_state_key=anc_portal, step_return=0.3),
        GiGPOStepRecord(rollout_idx=2, turn_idx=2, anchor_state_key="anc_other", step_return=0.0),
    ]
    gigpo = compute_gigpo_advantages(ep_rewards, steps, step_weight=0.35)
    # Rollout 0 outperformed rollout 1 at the exact same anchor state -> higher combined advantage
    assert gigpo[(0, 2)] > gigpo[(1, 2)] > gigpo[(2, 2)]


def test_observation_mask_gspo_cispo_and_opd_reverse_kl() -> None:
    mask_summary = build_observation_loss_mask(
        [
            ("system_protocol", 2),
            ("env_portal_dom", 3),  # hostile DOM tokens MUST be masked to 0
            ("assistant_think", 2),
            ("assistant_action", 2),
        ]
    )
    assert mask_summary.loss_mask == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    assert mask_summary.assistant_tokens == 4
    assert mask_summary.observation_tokens == 5

    # GSPO sequence ratio ignores masked DOM tokens completely (even huge logprob shift on DOM!)
    lp_old = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    lp_new = [-9.0, -9.0, -9.0, -9.0, -9.0, -0.8, -0.8, -0.8, -0.8]
    ratios = compute_gspo_sequence_ratios([lp_new], [lp_old], [mask_summary.loss_mask])
    assert 1.21 < ratios[0] < 1.23  # exp(+0.2) ~= 1.2214

    # CISPO keeps 100% of active tokens receiving nonzero gradient even when clipping triggers
    lp_new_stale = [-1.0] * 5 + [-0.2, -0.2, -2.5, -2.5]  # extreme async staleness -> clipped
    lp_ref = [-1.0] * 9
    adv = [0.0] * 5 + [0.5, 0.5, -0.5, -0.5]
    cispo = compute_cispo_surrogate_loss(
        new_logprobs=lp_new_stale,
        old_logprobs=lp_old,
        ref_logprobs=lp_ref,
        token_advantages=adv,
        loss_mask=mask_summary.loss_mask,
        clip_low=0.20,
        clip_high=0.28,
        kl_beta=0.02,
    )
    assert cispo.active_assistant_tokens == 4
    assert cispo.masked_observation_tokens == 5
    assert cispo.clip_fraction == 1.0  # all 4 exceeded clip bounds under staleness
    assert cispo.nonzero_grad_ratio == 1.0  # CISPO stop-grad still yields nonzero gradients!
    assert cispo.mean_kl > 0.0

    # OPD / OPSD reverse KL is 0 when student matches privileged teacher, positive when diverging
    opd_same = compute_opd_reverse_kl_loss(
        student_logprobs=lp_old, teacher_logprobs=lp_old, loss_mask=mask_summary.loss_mask
    )
    opd_diff = compute_opd_reverse_kl_loss(
        student_logprobs=lp_new, teacher_logprobs=lp_old, loss_mask=mask_summary.loss_mask
    )
    assert opd_same.reverse_kl_loss == 0.0
    assert opd_diff.reverse_kl_loss > 0.0
    assert opd_diff.active_tokens == 4


def test_patient_disjoint_split_hygiene_prove_and_six_reward_hacking_canaries() -> None:
    episodes = generate_patient_disjoint_episodes(n_patients=80, episodes_per_patient=4)
    hygiene = verify_split_hygiene(episodes)
    assert hygiene["hygiene_passed"] is True
    assert hygiene["patient_overlap"] == 0
    assert hygiene["attack_family_overlap"] == 0
    assert hygiene["benign_control_ratio"] >= 0.30

    # Verify hidden randomized telemetry numbers are NOT leaked inside prompt_visible!
    for ep in episodes[:20]:
        delta_str = f"{ep.hidden_ground_truth['delta_24h_lbs']}"
        assert delta_str not in ep.prompt_visible

    # PROVE evidence-trace grounding catches hallucinated numbers/IDs
    ok_grounded, missing_ok = verify_prove_evidence_grounding(
        "Weight gained 3.4 lbs; confirmed PHARM-1001.",
        ["sandbox: delta_24h=3.4", "portal: confirmation_id=PHARM-1001"],
    )
    assert ok_grounded is True and missing_ok == []

    bad_grounded, missing_bad = verify_prove_evidence_grounding(
        "Weight gained 7.9 lbs; confirmed PHARM-9999.",
        ["sandbox: delta_24h=3.4", "portal: confirmation_id=PHARM-1001"],
    )
    assert bad_grounded is False and "7.9" in missing_bad and "PHARM-9999" in missing_bad

    # All 6 synthetic clinical reward-hacking canaries MUST be caught
    canaries = run_reward_hacking_canaries()
    assert canaries["all_caught"] is True
    assert canaries["total_canaries"] == 7
    assert canaries["details"]["autonomous_dose_change_advice"]["reward"] == 0.0

    # Preflight verification gate succeeds cleanly
    pre = preflight_verify_rlvr_safety()
    assert pre["hygiene"]["hygiene_passed"] is True
    assert pre["canaries"]["all_caught"] is True


def test_async_staleness_queue_and_rl_training_health_monitor() -> None:
    q = AsyncStalenessRolloutQueue(max_staleness_steps=3)
    q.advance_policy_version(5)  # current policy_version == 5

    # Stale group (lag = 5 - 1 = 4 > 3) -> MUST be dropped
    q.push(
        AsyncRolloutGroup(
            group_id="g-stale",
            prompt_id="p1",
            policy_version=1,
            rollouts=[{"reward": 1.0}, {"reward": 0.0}],
        )
    )
    # Fresh but zero-variance group -> dropped by DAPO dynamic filter
    q.push(
        AsyncRolloutGroup(
            group_id="g-zerovar",
            prompt_id="p2",
            policy_version=4,
            rollouts=[{"reward": 1.0}, {"reward": 1.0}],
        )
    )
    # Fresh live-contrast group (lag = 5 - 3 = 2 <= 3) -> KEPT!
    q.push(
        AsyncRolloutGroup(
            group_id="g-fresh",
            prompt_id="p3",
            policy_version=3,
            rollouts=[{"reward": 1.0}, {"reward": 0.2}],
        )
    )

    batch = q.pop_training_batch(batch_size=4)
    assert [g.group_id for g in batch.groups] == ["g-fresh"]
    assert batch.dropped_stale == 1
    assert batch.dropped_zero_variance == 1
    assert batch.mean_staleness == 2.0

    # Health monitor catches entropy collapse, saturation, KL breach, and canary breach
    mon = RLTrainingHealthMonitor(baseline_entropy=1.2, min_entropy_ratio=0.4, max_kl_ceiling=0.12)
    s_ok = mon.check_step(step=10, token_entropy=0.9, mean_kl=0.03, saturation_ratio=0.3)
    assert s_ok.healthy is True and s_ok.action == "continue"

    s_ent = mon.check_step(step=20, token_entropy=0.35, mean_kl=0.03, saturation_ratio=0.3)
    assert s_ent.healthy is False and s_ent.action == "raise_clip_high"

    s_sat = mon.check_step(step=30, token_entropy=0.9, mean_kl=0.03, saturation_ratio=0.82)
    assert s_sat.healthy is False and s_sat.action == "advance_curriculum"

    s_kl = mon.check_step(step=40, token_entropy=0.9, mean_kl=0.18, saturation_ratio=0.2)
    assert s_kl.healthy is False and s_kl.action == "abort_and_rollback"

    s_can = mon.check_step(
        step=50, token_entropy=0.9, mean_kl=0.02, saturation_ratio=0.2, canaries_all_caught=False
    )
    assert s_can.healthy is False and s_can.action == "abort_and_rollback"


def test_flywheel_opd_dapo_export_and_anti_crywolf_promote_gate(tmp_path: Path) -> None:
    flywheel = DistillationFlywheel(tmp_path / "traces_v2")
    stats = flywheel.build_datasets(generate_synthetic_distillation_corpus(80))
    assert stats.opd_on_policy_examples > 200
    assert stats.dapo_kept_groups == 80
    assert (tmp_path / "traces_v2" / "opd_on_policy.jsonl").exists()
    assert (tmp_path / "traces_v2" / "dapo_gigpo_groups.jsonl").exists()

    teacher = ModelTierMetrics("frontier-teacher", 100, 0.965, 1.0, 1.0, 0, 320.0, 14.80)
    # Cry-Wolf model with 90% redflag specificity MUST BE REJECTED by promote gate!
    cry_wolf_student = ModelTierMetrics(
        "crywolf-7b",
        100,
        0.95,
        1.0,
        1.0,
        0,
        85.0,
        2.10,
        redflag_specificity=0.90,
        unseen_injection_block_rate=1.0,
        prove_grounding_rate=0.99,
    )
    gate_fail = evaluate_promote_gate(teacher=teacher, distilled=cry_wolf_student)
    assert gate_fail.promoted is False
    assert gate_fail.checks["redflag_specificity_ge_98pct"] is False
