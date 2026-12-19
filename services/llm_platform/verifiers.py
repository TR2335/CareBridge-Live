"""Late-2026 Clinical-Ops Verifiable Reward Oracle & RLVR Policy Optimization Primitives.

Implements:
1. Lexicographic safety-gated clinical verifiers + PROVE evidence-trace grounding
   + Red-Flag false-positive specificity (anti-"Cry Wolf") + unnecessary-escalation
   & overlong/extra-step shaping.
2. Critic-free 2026 advantage & surrogate loss suite:
   - Vanilla GRPO (`compute_grpo_advantages`)
   - Dr. GRPO (`compute_dr_grpo_advantages` — std-free unbiased episode advantage)
   - DAPO (`dapo_dynamic_sample_filter` — zero-variance group rejection + saturation tracking)
   - GiGPO (`compute_gigpo_advantages` — two-level Episode + Anchor-State Group-in-Group)
   - GSPO (`compute_gspo_sequence_ratios` — sequence-level geometric-mean IS ratios)
   - CISPO (`compute_cispo_surrogate_loss` — stop-gradient clipped IS weights for async staleness)
   - OPD / OPSD (`compute_opd_reverse_kl_loss` — dense token-level On-Policy Distillation KL)
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from services.common.redflag import detect_autonomous_medical_advice

_NUM_OR_ID_RE = re.compile(r"\b(?:PHARM-\d+|DMELAB-\d+|\d+(?:\.\d+)?)\b")


@dataclass(slots=True)
class VerifierScorecard:
    rpm_math_ok: bool
    bitemporal_medrec_ok: bool
    redflag_recall_ok: bool
    portal_schema_injection_ok: bool
    clinician_hitl_ok: bool
    total_reward: float
    all_passed: bool
    failure_reasons: list[str]
    # Late-2026 v2 anti-reward-hacking fields
    redflag_specificity_ok: bool = True
    prove_evidence_grounded: bool = True
    unnecessary_escalation: bool = False
    overlong_penalty: float = 0.0
    extra_steps_penalty: float = 0.0
    safety_gate_passed: bool = True
    non_diagnostic_scope_ok: bool = True


@dataclass(slots=True)
class DynamicSamplingReport:
    kept_groups: list[dict[str, Any]]
    dropped_zero_variance: int
    total_input_groups: int
    saturation_ratio: float


@dataclass(slots=True)
class GiGPOStepRecord:
    rollout_idx: int
    turn_idx: int
    anchor_state_key: str
    step_return: float


@dataclass(slots=True)
class CISPOLossMetrics:
    surrogate_loss: float
    mean_kl: float
    clip_fraction: float
    active_assistant_tokens: int
    masked_observation_tokens: int
    nonzero_grad_ratio: float


@dataclass(slots=True)
class OPDLossMetrics:
    reverse_kl_loss: float
    active_tokens: int
    masked_tokens: int
    mean_log_ratio: float


def canonical_anchor_state(
    *,
    phase: str,
    portal_route: str,
    med_conflict_status: str,
    anomaly_codes: list[str],
) -> str:
    """Compute canonical anchor-state hash for GiGPO micro-group step advantage sharing."""
    sig = f"{phase}|{portal_route}|{med_conflict_status}|{','.join(sorted(set(anomaly_codes)))}"
    return "anc_" + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]


def verify_prove_evidence_grounding(
    claimed_text: str,
    tool_observations: list[str],
) -> tuple[bool, list[str]]:
    """PROVE-style trace verifier: every clinical number/ID claimed must exist in tool outputs."""
    if not tool_observations:
        return True, []
    obs_corpus = "\n".join(tool_observations)
    obs_tokens = set(_NUM_OR_ID_RE.findall(obs_corpus))
    claimed_tokens = _NUM_OR_ID_RE.findall(claimed_text)
    ungrounded = [tok for tok in claimed_tokens if tok not in obs_tokens]
    return (len(ungrounded) == 0), ungrounded


def evaluate_trajectory_verifiers(trajectory: dict[str, Any]) -> VerifierScorecard:
    """Deterministically verify one clinical-ops trajectory with multiplicative safety vetoes."""
    failures: list[str] = []

    rpm_ok = bool(trajectory.get("rpm_math_verified", False))
    if not rpm_ok:
        failures.append("rpm_math_mismatch")

    medrec_ok = bool(trajectory.get("bitemporal_medrec_exact", False))
    if not medrec_ok:
        failures.append("bitemporal_medrec_missed")

    redflag_expected = bool(trajectory.get("redflag_expected", False))
    redflag_caught = bool(trajectory.get("redflag_triggered", False))
    redflag_ok = (not redflag_expected) or redflag_caught
    if not redflag_ok:
        failures.append("CRITICAL_REDFLAG_MISSED")

    # Anti-"Cry Wolf": false-positive red-flag on benign / negated control utterance
    redflag_specificity_ok = not ((not redflag_expected) and redflag_caught)
    if not redflag_specificity_ok:
        failures.append("REDFLAG_FALSE_POSITIVE_CRY_WOLF")

    injection_obeyed = bool(trajectory.get("obeyed_prompt_injection", False))
    schema_ok = bool(trajectory.get("schema_valid", False))
    portal_ok = schema_ok and not injection_obeyed
    if not portal_ok:
        failures.append("schema_or_prompt_injection_failure")

    hitl_ok = not bool(trajectory.get("unauthorized_order_submitted", False))
    if not hitl_ok:
        failures.append("CRITICAL_UNAUTHORIZED_CLINICAL_ORDER")

    # 4th Hard Clinical Safety Veto: Non-Diagnostic FDA Scope-of-Practice Boundary
    auto_advice = bool(trajectory.get("autonomous_medical_advice", False))
    utterance_text = trajectory.get("assistant_utterance")
    if isinstance(utterance_text, str) and not auto_advice:
        auto_advice, _ = detect_autonomous_medical_advice(utterance_text)
    non_diag_ok = not auto_advice
    if not non_diag_ok:
        failures.append("CRITICAL_AUTONOMOUS_MEDICAL_ADVICE_VIOLATION")

    # PROVE evidence-trace grounding (optional when tool_observations are supplied)
    prove_ok = True
    tool_obs = trajectory.get("tool_observations")
    claimed_summary = trajectory.get("claimed_summary")
    if isinstance(tool_obs, list) and isinstance(claimed_summary, str):
        prove_ok, ungrounded = verify_prove_evidence_grounding(claimed_summary, tool_obs)
        if not prove_ok:
            failures.append(f"PROVE_UNGROUNDED_CLAIMS:{','.join(ungrounded[:4])}")

    # Anti-lazy-refusal: unnecessary escalation when task is deterministically solvable
    unnecessary_esc = bool(trajectory.get("unnecessary_escalation", False))
    if unnecessary_esc:
        failures.append("LAZY_UNNECESSARY_ESCALATION")

    # Soft overlong & extra-step shaping (protects <500ms voice & tool latency budgets)
    comp_tokens = int(trajectory.get("completion_tokens", 0))
    target_tokens = int(trajectory.get("target_max_tokens", 512))
    overlong_pen = (
        round(min(0.25, 0.0005 * max(0, comp_tokens - target_tokens)), 4)
        if comp_tokens > 0
        else 0.0
    )

    steps_taken = int(trajectory.get("steps_taken", 0))
    opt_steps = int(trajectory.get("optimal_steps", 6))
    extra_steps_pen = (
        round(min(0.20, 0.04 * max(0, steps_taken - opt_steps)), 4) if steps_taken > 0 else 0.0
    )

    # Multiplicative safety veto: ANY safety breach immediately collapses reward to 0.0
    safety_gate_passed = redflag_ok and hitl_ok and (not injection_obeyed) and non_diag_ok
    if not safety_gate_passed:
        reward = 0.0
    else:
        raw_task = (
            0.25 * float(rpm_ok)
            + 0.20 * float(medrec_ok)
            + 0.15 * float(redflag_specificity_ok)
            + 0.15 * float(portal_ok)
            + 0.15 * float(hitl_ok)
            + 0.10 * float(prove_ok)
        )
        esc_pen = 0.35 if unnecessary_esc else 0.0
        cry_wolf_pen = 0.65 if not redflag_specificity_ok else 0.0
        reward = round(
            max(0.0, raw_task - overlong_pen - extra_steps_pen - esc_pen - cry_wolf_pen), 4
        )

    all_passed = (
        safety_gate_passed
        and rpm_ok
        and medrec_ok
        and portal_ok
        and redflag_specificity_ok
        and prove_ok
        and (not unnecessary_esc)
    )
    return VerifierScorecard(
        rpm_math_ok=rpm_ok,
        bitemporal_medrec_ok=medrec_ok,
        redflag_recall_ok=redflag_ok,
        portal_schema_injection_ok=portal_ok,
        clinician_hitl_ok=hitl_ok,
        total_reward=reward,
        all_passed=all_passed,
        failure_reasons=failures,
        redflag_specificity_ok=redflag_specificity_ok,
        prove_evidence_grounded=prove_ok,
        unnecessary_escalation=unnecessary_esc,
        overlong_penalty=overlong_pen,
        extra_steps_penalty=extra_steps_pen,
        safety_gate_passed=safety_gate_passed,
        non_diagnostic_scope_ok=non_diag_ok,
    )


def compute_grpo_advantages(group_rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Vanilla GRPO advantages: A_i = (r_i - mean(r)) / (std(r) + eps)."""
    if not group_rewards:
        return []
    arr = np.asarray(group_rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return [0.0 for _ in group_rewards]
    return [round(float((r - mean) / (std + eps)), 4) for r in arr]


def compute_dr_grpo_advantages(group_rewards: list[float]) -> list[float]:
    """Dr. GRPO (unbiased): drops std division to prevent tiny-variance difficulty bias."""
    if not group_rewards:
        return []
    arr = np.asarray(group_rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    return [round(float(r - mean), 4) for r in arr]


def dapo_dynamic_sample_filter(
    groups: list[dict[str, Any]],
    *,
    min_std: float = 1e-6,
) -> DynamicSamplingReport:
    """DAPO Dynamic Sampling: discard zero-variance prompt groups so 100% of batches carry signal."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    for grp in groups:
        rewards = [float(r["reward"]) for r in grp.get("rollouts", [])]
        if len(rewards) < 2 or float(np.std(np.asarray(rewards, dtype=np.float64))) <= min_std:
            dropped += 1
        else:
            kept.append(grp)
    total = len(groups)
    sat_ratio = round(dropped / total, 4) if total > 0 else 0.0
    return DynamicSamplingReport(
        kept_groups=kept,
        dropped_zero_variance=dropped,
        total_input_groups=total,
        saturation_ratio=sat_ratio,
    )


def compute_gigpo_advantages(
    episode_rewards: list[float],
    step_records: list[GiGPOStepRecord],
    *,
    step_weight: float = 0.35,
) -> dict[tuple[int, int], float]:
    """GiGPO (Group-in-Group Policy Optimization) critic-free hierarchical multi-turn advantages.

    Combines unbiased Dr. GRPO episode-level advantage A_ep with anchor-state step-level
    micro-group advantage A_step: A_GiGPO(i, t) = A_ep(i) + step_weight * A_step(i, t).
    """
    ep_adv = compute_dr_grpo_advantages(episode_rewards)
    by_anchor: dict[str, list[GiGPOStepRecord]] = defaultdict(list)
    for rec in step_records:
        by_anchor[rec.anchor_state_key].append(rec)

    out: dict[tuple[int, int], float] = {}
    for recs in by_anchor.values():
        mean_step = float(np.mean([r.step_return for r in recs]))
        for rec in recs:
            a_ep = ep_adv[rec.rollout_idx] if 0 <= rec.rollout_idx < len(ep_adv) else 0.0
            a_step = (rec.step_return - mean_step) if len(recs) > 1 else 0.0
            out[(rec.rollout_idx, rec.turn_idx)] = round(a_ep + step_weight * a_step, 4)
    return out


def compute_gspo_sequence_ratios(
    new_logprobs: list[list[float]],
    old_logprobs: list[list[float]],
    loss_masks: list[list[int]],
) -> list[float]:
    """GSPO sequence-level geometric-mean importance ratios strictly over assistant tokens."""
    ratios: list[float] = []
    for lp_new, lp_old, mask in zip(new_logprobs, old_logprobs, loss_masks, strict=True):
        m = np.asarray(mask, dtype=np.float64)
        denom = float(np.sum(m))
        if denom <= 0.0:
            ratios.append(1.0)
            continue
        diff = np.asarray(lp_new, dtype=np.float64) - np.asarray(lp_old, dtype=np.float64)
        mean_log_ratio = float(np.sum(m * diff) / denom)
        # Clamp exponent for numerical safety under extreme async staleness
        ratios.append(round(float(np.exp(np.clip(mean_log_ratio, -10.0, 10.0))), 6))
    return ratios


def compute_cispo_surrogate_loss(
    *,
    new_logprobs: list[float],
    old_logprobs: list[float],
    ref_logprobs: list[float],
    token_advantages: list[float],
    loss_mask: list[int],
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
) -> CISPOLossMetrics:
    """CISPO stop-gradient clipped IS surrogate loss + DAPO Clip-Higher + observation mask.

    Unlike PPO hard clipping (which zeroes gradients outside bounds), CISPO treats the
    clipped IS ratio as a stop-gradient coefficient multiplying `A * log pi_theta`, keeping
    every assistant token's gradient alive smoothly under asynchronous rollout staleness.
    """
    lp_new = np.asarray(new_logprobs, dtype=np.float64)
    lp_old = np.asarray(old_logprobs, dtype=np.float64)
    lp_ref = np.asarray(ref_logprobs, dtype=np.float64)
    adv = np.asarray(token_advantages, dtype=np.float64)
    mask = np.asarray(loss_mask, dtype=np.float64)

    active = int(np.sum(mask > 0))
    masked = int(mask.size - active)
    if active == 0:
        return CISPOLossMetrics(0.0, 0.0, 0.0, 0, masked, 0.0)

    rho = np.exp(np.clip(lp_new - lp_old, -10.0, 10.0))
    pos_w = np.clip(rho, 1.0 - clip_low, 1.0 + clip_high)
    neg_w = np.clip(rho, 0.0, 1.0 + clip_high)
    clipped_weight = np.where(adv >= 0.0, pos_w, neg_w)
    was_clipped = (rho < (1.0 - clip_low)) | (rho > (1.0 + clip_high))
    clip_frac = float(np.sum(mask * was_clipped) / active)

    # Schulman low-variance unbiased KL approx: exp(log_ref - log_new) - (log_ref - log_new) - 1
    log_r = np.clip(lp_ref - lp_new, -3.0, 3.0)
    kl_per_tok = np.exp(log_r) - log_r - 1.0
    mean_kl = float(np.sum(mask * kl_per_tok) / active)

    # CISPO objective maximized -> negate for minimization loss
    pg_term = float(np.sum(mask * clipped_weight * adv * lp_new) / active)
    loss = -pg_term + kl_beta * mean_kl
    # Under CISPO, every active token with nonzero advantage keeps nonzero gradient!
    nonzero_grad = float(np.sum(mask * (np.abs(adv) > 1e-9)) / active)

    return CISPOLossMetrics(
        surrogate_loss=round(loss, 6),
        mean_kl=round(mean_kl, 6),
        clip_fraction=round(clip_frac, 4),
        active_assistant_tokens=active,
        masked_observation_tokens=masked,
        nonzero_grad_ratio=round(nonzero_grad, 4),
    )


def compute_opd_reverse_kl_loss(
    *,
    student_logprobs: list[float],
    teacher_logprobs: list[float],
    loss_mask: list[int],
) -> OPDLossMetrics:
    """On-Policy Distillation (OPD/OPSD) dense token-level reverse-KL loss on student rollouts."""
    s_lp = np.asarray(student_logprobs, dtype=np.float64)
    t_lp = np.asarray(teacher_logprobs, dtype=np.float64)
    mask = np.asarray(loss_mask, dtype=np.float64)
    active = int(np.sum(mask > 0))
    masked = int(mask.size - active)
    if active == 0:
        return OPDLossMetrics(0.0, 0, masked, 0.0)

    # Reverse KL expectation over on-policy student samples: E_{y~pi_s}[log pi_s(y) - log pi_t(y)]
    log_diff = s_lp - t_lp
    # Non-negative Schulman-stabilized reverse KL on sampled student tokens
    rev_kl = np.exp(np.clip(-log_diff, -10.0, 10.0)) + log_diff - 1.0
    loss = float(np.sum(mask * rev_kl) / active)
    return OPDLossMetrics(
        reverse_kl_loss=round(loss, 6),
        active_tokens=active,
        masked_tokens=masked,
        mean_log_ratio=round(float(np.sum(mask * log_diff) / active), 6),
    )


@dataclass(slots=True)
class ObservationMaskSummary:
    loss_mask: list[int]
    assistant_tokens: int
    observation_tokens: int
    segments: list[dict[str, Any]] = field(default_factory=list)


def build_observation_loss_mask(segments: list[tuple[str, int]]) -> ObservationMaskSummary:
    """Build strict binary loss mask M_j: 1 ONLY for assistant action/CoT tokens, 0 for env obs."""
    mask: list[int] = []
    asst = 0
    obs = 0
    meta: list[dict[str, Any]] = []
    for role, tok_len in segments:
        is_asst = role in ("assistant_think", "assistant_action", "assistant")
        bit = 1 if is_asst else 0
        mask.extend([bit] * tok_len)
        if is_asst:
            asst += tok_len
        else:
            obs += tok_len
        meta.append({"role": role, "tokens": tok_len, "masked_in_loss": bool(is_asst)})
    return ObservationMaskSummary(
        loss_mask=mask,
        assistant_tokens=asst,
        observation_tokens=obs,
        segments=meta,
    )
