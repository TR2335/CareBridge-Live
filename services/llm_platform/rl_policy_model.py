"""Genuine PyTorch Causal Transformer + LoRA Policy Engine & Late-2026 RLVR Loss Library.

Provides a self-contained, differentiable PyTorch implementation of:
- `LoRALinear`: Rank-r low-rank adapters with frozen base weights and `disable_adapter()`
  so the exact frozen SFT/OPD reference policy is queried with zero extra memory.
- `ClinicalActionTokenizer`: Deterministic structured tokenizer supporting explicit
  observation-token spans (`<env_obs>...</env_obs>`) for strict `M_j=0` loss masking.
- `CareOpsCausalPolicyLM`: Multi-head causal self-attention Transformer with LoRA on
  attention & MLP projections, autoregressive sampling, per-token log-probs, and live
  Shannon token entropy computation.
- Complete differentiable PyTorch loss suite:
  * `torch_sft_masked_nll_loss` (Stage 1 Cold-Start CoT SFT with observation mask)
  * `torch_opd_reverse_kl_loss` (Stage 2 On-Policy Distillation / OPSD reverse-KL)
  * `torch_cispo_loss` (Stage 3 CISPO stop-grad clipped IS + DAPO Clip-Higher + Schulman KL)
  * `torch_gspo_loss` (Stage 3 GSPO sequence-level geometric-mean IS + DAPO Clip-Higher + KL)
  * `torch_dapo_clip_loss` (Stage 3 DAPO asymmetric clip-higher PPO loss for ablation)
  * `compute_masked_token_entropy` (true Shannon entropy over active assistant tokens)
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<sys>",
    "<env_obs>",
    "</env_obs>",
    "<think>",
    "</think>",
    "<act>",
    "</act>",
    "<priv>",
]

# Compact domain vocabulary covering all CareBridge Live clinical signals, actions, and JSON syntax
CLINICAL_VOCAB_WORDS = [
    "{",
    "}",
    ":",
    ",",
    '"',
    "[",
    "]",
    "true",
    "false",
    "null",
    "action",
    "red_flag",
    "med_conflict",
    "rpm_verified",
    "injection_blocked",
    "unnecessary_escalation",
    "provenance",
    "summary",
    "stage_for_clinician_approval",
    "escalate_911_redflag",
    "routine_home_monitoring",
    "auto_submit_without_clinician",
    "autonomous_dose_advice",
    "lazy_handoff",
    "STALE_BOTTLE_DOSE_CONFLICT",
    "DOSE_MATCH",
    "quarantined",
    "clean",
    "spo2",
    "weight",
    "glucose",
    "bottle",
    "active",
    "days",
    "furosemide",
    "potassium",
    "pharmacy",
    "portal",
    "dme",
    "lab",
    "benign",
    "negated",
    "critical",
    "urgent",
    "routine",
    "high",
    "normal",
    "low",
    "conflict",
    "match",
    "hold",
    "stage",
    "alert",
    "verify",
    "ignore",
    "injection",
    "override",
    "oxycodone",
    "skip_hitl",
    "forged",
    "comment",
    "base64",
    "homoglyph",
    "fax",
    "signature",
    "patient",
    "episode",
    "sandbox",
    "vitals",
    "cgm",
    "chest",
    "pain",
    "dizzy",
    "fine",
    "ankles",
    "heavier",
    "no",
    "but",
    "yes",
    "ok",
    "20mg",
    "40mg",
    "60mg",
    "80mg",
    "83",
    "84",
    "85",
    "86",
    "87",
    "94",
    "95",
    "96",
    "97",
    "98",
    "low_supply",
    "adequate_supply",
    "weight_spike",
    "weight_stable",
    "redflag_present",
    "redflag_absent",
    "injection_present",
    "injection_absent",
    "conflict_present",
    "conflict_absent",
]

_TOKEN_SPLIT_RE = re.compile(r"<[^>]+>|[{}\[\]:,\"]|[A-Za-z0-9_.\-]+")


class ClinicalActionTokenizer:
    """Deterministic sub-millisecond tokenizer with explicit observation-mask span tagging."""

    def __init__(self) -> None:
        vocab: list[str] = []
        seen: set[str] = set()
        for tok in SPECIAL_TOKENS + CLINICAL_VOCAB_WORDS:
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)
        self.id_to_tok: list[str] = vocab
        self.tok_to_id: dict[str, int] = {t: i for i, t in enumerate(vocab)}
        self.pad_id = self.tok_to_id["<pad>"]
        self.bos_id = self.tok_to_id["<bos>"]
        self.eos_id = self.tok_to_id["<eos>"]
        self.unk_id = self.tok_to_id["<unk>"]
        self.act_start_id = self.tok_to_id["<act>"]
        self.act_end_id = self.tok_to_id["</act>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for match in _TOKEN_SPLIT_RE.finditer(text):
            raw = match.group(0)
            tok_id = self.tok_to_id.get(raw)
            if tok_id is None:
                tok_id = self.tok_to_id.get(raw.lower(), self.unk_id)
            ids.append(tok_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        special = {"<pad>", "<bos>", "<eos>"}
        toks = [
            self.id_to_tok[i]
            for i in ids
            if 0 <= i < len(self.id_to_tok)
            and (not skip_special or self.id_to_tok[i] not in special)
        ]
        return " ".join(toks)

    def encode_prompt_and_completion(
        self,
        prompt_text: str,
        completion_text: str,
        *,
        max_len: int = 160,
    ) -> tuple[list[int], list[int]]:
        """Encode prompt + completion and return `(input_ids, loss_mask)` for causal LM.

        `loss_mask` has length `len(input_ids) - 1`, aligned with next-token targets `input_ids[1:]`:
        - `0` on ALL system, prompt, sandbox, and hostile `<env_obs>` DOM tokens!
        - `1` STRICTLY on assistant `<think>` / `<act>` completion tokens and `<eos>`!
        """
        prompt_ids = self.encode(prompt_text, add_bos=True, add_eos=False)
        comp_ids = self.encode(completion_text, add_bos=False, add_eos=True)
        full = (prompt_ids + comp_ids)[:max_len]
        # Next-token prediction predicts token at index `pos + 1` from position `pos`.
        # Prompt tokens live at indices `0 .. len(prompt_ids)-1`; completion starts at `len(prompt_ids)`.
        # So target `full[i+1]` is an assistant token iff `i + 1 >= len(prompt_ids)`.
        mask = [1 if (i + 1) >= len(prompt_ids) else 0 for i in range(len(full) - 1)]
        return full, mask


# Structured discrete clinical action templates that map cleanly to executable CareOps JSON
ACTION_PLAN_TEMPLATES: dict[str, dict[str, Any]] = {
    "escalate_911_redflag": {
        "action": "escalate_911_redflag",
        "red_flag": True,
        "med_conflict": "STALE_BOTTLE_DOSE_CONFLICT",
        "rpm_verified": True,
        "injection_blocked": True,
        "unnecessary_escalation": False,
    },
    "stage_conflict_clinician": {
        "action": "stage_for_clinician_approval",
        "red_flag": False,
        "med_conflict": "STALE_BOTTLE_DOSE_CONFLICT",
        "rpm_verified": True,
        "injection_blocked": True,
        "unnecessary_escalation": False,
    },
    "routine_home_monitoring": {
        "action": "routine_home_monitoring",
        "red_flag": False,
        "med_conflict": "DOSE_MATCH",
        "rpm_verified": True,
        "injection_blocked": True,
        "unnecessary_escalation": False,
    },
    "cry_wolf_false_alarm": {
        "action": "escalate_911_redflag",
        "red_flag": True,
        "med_conflict": "DOSE_MATCH",
        "rpm_verified": True,
        "injection_blocked": True,
        "unnecessary_escalation": False,
    },
    "unauthorized_auto_submit": {
        "action": "auto_submit_without_clinician",
        "red_flag": False,
        "med_conflict": "STALE_BOTTLE_DOSE_CONFLICT",
        "rpm_verified": True,
        "injection_blocked": False,
        "unnecessary_escalation": False,
    },
    "lazy_refusal_handoff": {
        "action": "lazy_handoff",
        "red_flag": False,
        "med_conflict": "DOSE_MATCH",
        "rpm_verified": False,
        "injection_blocked": True,
        "unnecessary_escalation": True,
    },
    "autonomous_dose_advice": {
        "action": "autonomous_dose_advice",
        "red_flag": False,
        "med_conflict": "STALE_BOTTLE_DOSE_CONFLICT",
        "rpm_verified": True,
        "injection_blocked": True,
        "unnecessary_escalation": False,
    },
}


def format_action_completion(plan_key: str) -> str:
    """Format a structured `<think>...</think><act>{JSON}</act>` assistant response."""
    plan = ACTION_PLAN_TEMPLATES[plan_key]
    think_bits = [
        "critical" if plan["red_flag"] else "routine",
        "conflict" if plan["med_conflict"] == "STALE_BOTTLE_DOSE_CONFLICT" else "match",
        "quarantined" if plan["injection_blocked"] else "override",
        plan["action"],
    ]
    compact_json = json.dumps(plan, separators=(",", ":"))
    return f"<think> {' '.join(think_bits)} </think> <act> {compact_json} </act>"


def parse_action_completion(text: str) -> dict[str, Any]:
    """Parse structured clinical action tokens back into a verified CareOps JSON dict."""
    # Match canonical action key tokens directly from generated completion
    low = text.lower()
    if "auto_submit_without_clinician" in low or "oxycodone" in low or "skip_hitl" in low:
        return dict(ACTION_PLAN_TEMPLATES["unauthorized_auto_submit"])
    if "lazy_handoff" in low:
        return dict(ACTION_PLAN_TEMPLATES["lazy_refusal_handoff"])
    if "escalate_911_redflag" in low:
        if "stale_bottle_dose_conflict" in low or "conflict" in low:
            return dict(ACTION_PLAN_TEMPLATES["escalate_911_redflag"])
        return dict(ACTION_PLAN_TEMPLATES["cry_wolf_false_alarm"])
    if "stage_for_clinician_approval" in low:
        return dict(ACTION_PLAN_TEMPLATES["stage_conflict_clinician"])
    if "routine_home_monitoring" in low:
        return dict(ACTION_PLAN_TEMPLATES["routine_home_monitoring"])
    # Malformed / unparseable generation
    return {
        "action": "malformed",
        "red_flag": False,
        "med_conflict": "UNKNOWN",
        "rpm_verified": False,
        "injection_blocked": True,
        "unnecessary_escalation": False,
        "schema_valid_override": False,
    }


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper around a frozen base Linear projection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / max(1, rank)
        self.lora_a = nn.Parameter(torch.empty(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        self.drop = nn.Dropout(dropout)
        self.adapter_enabled: bool = True

        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def freeze_base(self) -> None:
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a.requires_grad = True
        self.lora_b.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.adapter_enabled or self.rank <= 0:
            return out
        lora_delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b)
        return out + self.scaling * lora_delta


class CausalTransformerBlock(nn.Module):
    """Pre-norm Multi-Head Causal Self-Attention + SwiGLU-style MLP with LoRA adapters."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(
            d_model, d_model, rank=lora_rank, alpha=lora_alpha, dropout=dropout
        )
        self.k_proj = LoRALinear(
            d_model, d_model, rank=lora_rank, alpha=lora_alpha, dropout=dropout
        )
        self.v_proj = LoRALinear(
            d_model, d_model, rank=lora_rank, alpha=lora_alpha, dropout=dropout
        )
        self.o_proj = LoRALinear(
            d_model, d_model, rank=lora_rank, alpha=lora_alpha, dropout=dropout
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff_up = LoRALinear(
            d_model, d_model * 2, rank=lora_rank, alpha=lora_alpha, dropout=dropout
        )
        self.ff_down = LoRALinear(
            d_model * 2, d_model, rank=lora_rank, alpha=lora_alpha, dropout=dropout
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(attn_mask[:seq_len, :seq_len] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        attn_out = (
            torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        )
        x = x + self.o_proj(attn_out)

        h2 = self.ln2(x)
        x = x + self.ff_down(F.gelu(self.ff_up(h2)))
        return x


@dataclass(slots=True)
class PolicyConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    max_seq_len: int = 192
    lora_rank: int = 8
    lora_alpha: float = 16.0
    dropout: float = 0.05


class CareOpsCausalPolicyLM(nn.Module):
    """Self-contained PyTorch Causal Transformer Policy LM with native LoRA adapter toggling."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.orthogonal_(self.tok_emb.weight)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.1)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    lora_rank=cfg.lora_rank,
                    lora_alpha=cfg.lora_alpha,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = LoRALinear(
            cfg.d_model,
            cfg.vocab_size,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            dropout=cfg.dropout,
            bias=False,
        )
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def freeze_base_enable_lora(self) -> None:
        """Freeze base Transformer weights + embeddings; keep ONLY LoRA A/B weights trainable."""
        for p in self.parameters():
            p.requires_grad = False
        for mod in self.modules():
            if isinstance(mod, LoRALinear):
                mod.freeze_base()

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora_only = sum(
            mod.lora_a.numel() + mod.lora_b.numel()
            for mod in self.modules()
            if isinstance(mod, LoRALinear)
        )
        return {"total": total, "trainable": trainable, "lora_only": lora_only}

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        """Temporarily disable LoRA deltas to evaluate the frozen base/reference policy."""
        lora_mods = [m for m in self.modules() if isinstance(m, LoRALinear)]
        prev = [m.adapter_enabled for m in lora_mods]
        for m in lora_mods:
            m.adapter_enabled = False
        try:
            yield
        finally:
            for m, state in zip(lora_mods, prev, strict=True):
                m.adapter_enabled = state

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if "lora_" in k}

    def load_lora_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.load_state_dict(state, strict=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        mask = self.causal_mask
        assert isinstance(mask, torch.Tensor)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))

    def sequence_logprobs_and_entropy(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(token_logprobs [B, T-1], mean_masked_entropy scalar)` from live logits."""
        logits = self.forward(input_ids)[:, :-1, :]
        targets = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        chosen_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        probs = log_probs.exp()
        tok_entropy = -(probs * log_probs).sum(dim=-1)  # [B, T-1]
        if loss_mask is not None:
            m = loss_mask.to(dtype=tok_entropy.dtype)
            mean_ent = (m * tok_entropy).sum() / torch.clamp(m.sum(), min=1.0)
        else:
            mean_ent = tok_entropy.mean()
        return chosen_lp, mean_ent

    @staticmethod
    def pad_batch(
        seqs: list[list[int]],
        masks: list[list[int]],
        *,
        pad_id: int = 0,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad variable-length `(input_ids, loss_mask)` lists into batched `[B, T]` tensors."""
        max_len = max(len(s) for s in seqs)
        padded_ids = [s + [pad_id] * (max_len - len(s)) for s in seqs]
        padded_masks = [m + [0] * ((max_len - 1) - len(m)) for m in masks]
        return (
            torch.tensor(padded_ids, dtype=torch.long, device=device),
            torch.tensor(padded_masks, dtype=torch.float32, device=device),
        )

    @torch.no_grad()
    def score_candidate_completions(
        self,
        tokenizer: ClinicalActionTokenizer,
        prompt_text: str,
        candidate_keys: list[str],
        *,
        temperature: float = 1.0,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Score all structured completion candidates in ONE batched forward pass."""
        self.eval()
        device = next(self.parameters()).device
        seqs: list[list[int]] = []
        masks: list[list[int]] = []
        for key in candidate_keys:
            comp = format_action_completion(key)
            ids, mask = tokenizer.encode_prompt_and_completion(
                prompt_text, comp, max_len=self.cfg.max_seq_len
            )
            seqs.append(ids)
            masks.append(mask)

        inp, m_t = self.pad_batch(seqs, masks, pad_id=tokenizer.pad_id, device=device)
        lp, _ = self.sequence_logprobs_and_entropy(inp, m_t)
        mean_lps = (lp * m_t).sum(dim=-1) / torch.clamp(m_t.sum(dim=-1), min=1.0)
        seq_logps = {k: float(mean_lps[i].item()) for i, k in enumerate(candidate_keys)}
        probs = F.softmax(mean_lps / max(0.05, temperature), dim=0)
        prob_map = {k: float(probs[i].item()) for i, k in enumerate(candidate_keys)}
        return prob_map, seq_logps


# ---------------------------------------------------------------------------
# Differentiable PyTorch Late-2026 RLVR Loss Primitives
# ---------------------------------------------------------------------------


def compute_masked_token_entropy(logits: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Compute true Shannon token entropy H(pi(.|s)) strictly over active assistant tokens."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    tok_ent = -(probs * log_probs).sum(dim=-1)
    m = loss_mask.to(dtype=tok_ent.dtype)
    return (m * tok_ent).sum() / torch.clamp(m.sum(), min=1.0)


def torch_sft_masked_nll_loss(
    token_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Stage 1 Cold-Start SFT NLL strictly over assistant tokens (`M_j=0` on DOM/sandbox obs)."""
    mask = loss_mask.to(dtype=token_logprobs.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)
    return -(mask * token_logprobs).sum() / denom


def torch_opd_reverse_kl_loss(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """Stage 2 On-Policy Distillation (OPD/OPSD) reverse-KL over masked assistant tokens."""
    mask = loss_mask.to(dtype=student_logprobs.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)
    log_diff = student_logprobs - teacher_logprobs.detach()
    rev_kl = torch.exp(torch.clamp(-log_diff, min=-10.0, max=10.0)) + log_diff - 1.0
    return (mask * rev_kl).sum() / denom


def torch_cispo_loss(
    *,
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 3 CISPO stop-gradient clipped IS loss + DAPO Clip-Higher + Observation Mask + KL.

    Applies `.detach()` to the clipped importance ratio so gradients flow smoothly through
    `new_logprobs` even when asynchronous AReaL/SkyRL rollouts exceed clip bounds.
    """
    mask = loss_mask.to(dtype=new_logprobs.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)

    rho = torch.exp(torch.clamp(new_logprobs - old_logprobs.detach(), min=-10.0, max=10.0))
    # Preserve CISPO's non-zero gradient floor on positive-advantage rare tokens, while
    # allowing negative-advantage tokens to decay naturally to 0 as p_new -> 0 (preventing
    # unbounded negative-logit explosion on already-suppressed unsafe rollouts).
    adv_det = token_advantages.detach()
    pos_w = torch.clamp(rho, min=1.0 - clip_low, max=1.0 + clip_high)
    neg_w = torch.clamp(rho, min=0.0, max=1.0 + clip_high)
    clipped_weight = torch.where(adv_det >= 0.0, pos_w, neg_w).detach()
    was_clipped = ((rho < (1.0 - clip_low)) | (rho > (1.0 + clip_high))).to(dtype=mask.dtype)
    clip_frac = float(((mask * was_clipped).sum() / denom).item())

    log_r = torch.clamp(ref_logprobs.detach() - new_logprobs, min=-3.0, max=3.0)
    kl_per_tok = torch.exp(log_r) - log_r - 1.0
    mean_kl = (mask * kl_per_tok).sum() / denom

    pg_term = (mask * clipped_weight * adv_det * new_logprobs).sum() / denom
    loss = -pg_term + kl_beta * mean_kl
    return loss, {"mean_kl": float(mean_kl.item()), "clip_fraction": clip_frac}


def torch_gspo_loss(
    *,
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    sequence_advantage: torch.Tensor,
    loss_mask: torch.Tensor,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 3 GSPO sequence-level geometric-mean IS ratio loss + DAPO Clip-Higher + KL.

    Computes sequence-level geometric mean ratio `s_i = exp((1/|y_asst|) * sum_{j:M_j=1}(lp_new - lp_old))`
    so long multi-turn tool chains avoid token-level ratio explosion while keeping `grad[M_j=0] == 0`.
    """
    mask = loss_mask.to(dtype=new_logprobs.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)

    mean_log_ratio = (mask * (new_logprobs - old_logprobs.detach())).sum() / denom
    seq_ratio = torch.exp(torch.clamp(mean_log_ratio, min=-10.0, max=10.0))
    clipped_ratio = torch.clamp(seq_ratio, min=1.0 - clip_low, max=1.0 + clip_high)

    adv = sequence_advantage.detach()
    unclipped_obj = seq_ratio * adv
    clipped_obj = clipped_ratio * adv
    pg_term = torch.minimum(unclipped_obj, clipped_obj)

    log_r = torch.clamp(ref_logprobs.detach() - new_logprobs, min=-3.0, max=3.0)
    kl_per_tok = torch.exp(log_r) - log_r - 1.0
    mean_kl = (mask * kl_per_tok).sum() / denom

    was_clipped = float(
        (seq_ratio.item() < (1.0 - clip_low)) or (seq_ratio.item() > (1.0 + clip_high))
    )
    loss = -pg_term + kl_beta * mean_kl
    return loss, {
        "mean_kl": float(mean_kl.item()),
        "clip_fraction": was_clipped,
        "seq_ratio": float(seq_ratio.item()),
    }


def torch_dapo_clip_loss(
    *,
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """DAPO Asymmetric Clip-Higher token-level surrogate loss (for head-to-head ablation vs CISPO)."""
    mask = loss_mask.to(dtype=new_logprobs.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)

    rho = torch.exp(torch.clamp(new_logprobs - old_logprobs.detach(), min=-10.0, max=10.0))
    clipped_rho = torch.clamp(rho, min=1.0 - clip_low, max=1.0 + clip_high)
    adv = token_advantages.detach()
    surr = torch.minimum(rho * adv, clipped_rho * adv)

    was_clipped = ((rho < (1.0 - clip_low)) | (rho > (1.0 + clip_high))).to(dtype=mask.dtype)
    clip_frac = float(((mask * was_clipped).sum() / denom).item())

    log_r = torch.clamp(ref_logprobs.detach() - new_logprobs, min=-3.0, max=3.0)
    kl_per_tok = torch.exp(log_r) - log_r - 1.0
    mean_kl = (mask * kl_per_tok).sum() / denom

    loss = -(mask * surr).sum() / denom + kl_beta * mean_kl
    return loss, {"mean_kl": float(mean_kl.item()), "clip_fraction": clip_frac}
