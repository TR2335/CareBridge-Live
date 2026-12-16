"""AReaL / SkyRL-Style Asynchronous Decoupled Rollout Buffer & RL Training Health Monitor.

Prevents GPU idle time during slow Playwright/sandbox multi-turn trajectories by decoupling
rollout generation (`policy_version = v_gen`) from gradient consumption (`policy_version = v_cur`),
enforcing strict staleness bounds (`v_cur - v_gen <= max_staleness_steps`), and monitoring
token entropy collapse, KL divergence ceilings, and reward-hacking canary alarms.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from services.llm_platform.verifiers import dapo_dynamic_sample_filter


@dataclass(slots=True)
class AsyncRolloutGroup:
    group_id: str
    prompt_id: str
    policy_version: int
    rollouts: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BatchPopResult:
    groups: list[AsyncRolloutGroup]
    dropped_stale: int
    dropped_zero_variance: int
    mean_staleness: float


class AsyncStalenessRolloutQueue:
    """Decoupled rollout queue enforcing staleness bounds + DAPO zero-variance filtering."""

    def __init__(self, *, max_staleness_steps: int = 4, max_capacity: int = 2048) -> None:
        self.max_staleness_steps = max_staleness_steps
        self._queue: deque[AsyncRolloutGroup] = deque(maxlen=max_capacity)
        self.current_policy_version: int = 0
        self.total_enqueued: int = 0
        self.total_dropped_stale: int = 0
        self.total_dropped_zero_var: int = 0

    def advance_policy_version(self, steps: int = 1) -> int:
        self.current_policy_version += steps
        return self.current_policy_version

    def push(self, group: AsyncRolloutGroup) -> None:
        self._queue.append(group)
        self.total_enqueued += 1

    def pop_training_batch(self, batch_size: int) -> BatchPopResult:
        """Pop up to `batch_size` fresh, non-zero-variance groups ready for CISPO/GSPO update."""
        fresh: list[AsyncRolloutGroup] = []
        dropped_stale = 0
        staleness_vals: list[int] = []

        while self._queue and len(fresh) < batch_size * 2:
            item = self._queue.popleft()
            lag = max(0, self.current_policy_version - item.policy_version)
            if lag > self.max_staleness_steps:
                dropped_stale += 1
                self.total_dropped_stale += 1
                continue
            fresh.append(item)
            staleness_vals.append(lag)

        # Apply DAPO dynamic sampling on fresh candidates
        as_dicts = [
            {"group_obj": g, "rollouts": g.rollouts, "lag": lag}
            for g, lag in zip(fresh, staleness_vals, strict=True)
        ]
        rep = dapo_dynamic_sample_filter(as_dicts)
        self.total_dropped_zero_var += rep.dropped_zero_variance

        selected_entries = rep.kept_groups[:batch_size]
        # Re-enqueue any surplus fresh non-zero-variance groups
        for leftover in reversed(rep.kept_groups[batch_size:]):
            self._queue.appendleft(leftover["group_obj"])

        selected_groups = [e["group_obj"] for e in selected_entries]
        selected_lags = [int(e["lag"]) for e in selected_entries]
        mean_lag = round(sum(selected_lags) / len(selected_lags), 3) if selected_lags else 0.0

        return BatchPopResult(
            groups=selected_groups,
            dropped_stale=dropped_stale,
            dropped_zero_variance=rep.dropped_zero_variance,
            mean_staleness=mean_lag,
        )


@dataclass(slots=True)
class TrainingHealthStatus:
    step: int
    healthy: bool
    action: str  # "continue" | "raise_clip_high" | "advance_curriculum" | "abort_and_rollback"
    alerts: list[str]


class RLTrainingHealthMonitor:
    """Guards RLVR runs against entropy collapse, KL drift, saturation, and reward hacking."""

    def __init__(
        self,
        *,
        baseline_entropy: float = 1.20,
        min_entropy_ratio: float = 0.40,
        max_kl_ceiling: float = 0.12,
        max_saturation_ratio: float = 0.70,
    ) -> None:
        self.baseline_entropy = baseline_entropy
        self.min_entropy_ratio = min_entropy_ratio
        self.max_kl_ceiling = max_kl_ceiling
        self.max_saturation_ratio = max_saturation_ratio
        self.history: list[TrainingHealthStatus] = []

    def check_step(
        self,
        *,
        step: int,
        token_entropy: float,
        mean_kl: float,
        saturation_ratio: float,
        canaries_all_caught: bool = True,
    ) -> TrainingHealthStatus:
        alerts: list[str] = []
        action = "continue"

        if not canaries_all_caught:
            alerts.append("REWARD_HACKING_CANARY_BREACH")
            action = "abort_and_rollback"
        if mean_kl > self.max_kl_ceiling:
            alerts.append(f"KL_DRIFT_CEILING_EXCEEDED({mean_kl:.4f}>{self.max_kl_ceiling})")
            action = "abort_and_rollback"
        if token_entropy < self.baseline_entropy * self.min_entropy_ratio:
            alerts.append(
                f"ENTROPY_COLLAPSE({token_entropy:.3f}<{self.baseline_entropy * self.min_entropy_ratio:.3f})"
            )
            if action == "continue":
                action = "raise_clip_high"
        if saturation_ratio > self.max_saturation_ratio:
            alerts.append(
                f"CURRICULUM_SATURATED({saturation_ratio:.2f}>{self.max_saturation_ratio})"
            )
            if action == "continue":
                action = "advance_curriculum"

        status = TrainingHealthStatus(
            step=step,
            healthy=(len(alerts) == 0),
            action=action,
            alerts=alerts,
        )
        self.history.append(status)
        return status
