"""Loss functions and calibration metrics for Jevmma training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_kl_distillation_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    num_choices: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute batch-mean KL(target_probs || softmax(masked_logits)) over active choice slots."""
    max_choices = logits.size(-1)
    slots = torch.arange(max_choices, device=logits.device).unsqueeze(0)
    active_mask = slots < num_choices.to(logits.device).unsqueeze(1)

    masked_logits = logits.masked_fill(~active_mask, -1e4)
    log_probs = F.log_softmax(masked_logits, dim=-1)

    targets = target_probs.to(device=logits.device, dtype=torch.float32) * active_mask.float()
    targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(eps)

    # KL(P || Q) = sum(P * (log(P) - log(Q))) over active slots
    safe_targets = targets.clamp_min(eps)
    kl_per_slot = torch.where(
        active_mask & (targets > 0),
        targets * (safe_targets.log() - log_probs),
        torch.zeros_like(targets),
    )
    return kl_per_slot.sum(dim=-1).mean()


def symmetric_kl_consistency_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    num_choices: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Symmetric KL divergence 0.5 * (KL(P_a || P_b) + KL(P_b || P_a)) for metamorphic pairs.

    Both ``logits_a`` and ``logits_b`` must already be aligned into the same option ordering.
    """
    max_choices = logits_a.size(-1)
    slots = torch.arange(max_choices, device=logits_a.device).unsqueeze(0)
    active_mask = slots < num_choices.to(logits_a.device).unsqueeze(1)

    la = logits_a.masked_fill(~active_mask, -1e4)
    lb = logits_b.masked_fill(~active_mask, -1e4)

    log_pa = F.log_softmax(la, dim=-1)
    log_pb = F.log_softmax(lb, dim=-1)
    pa = log_pa.exp().clamp_min(eps) * active_mask.float()
    pb = log_pb.exp().clamp_min(eps) * active_mask.float()

    kl_ab = torch.where(active_mask, pa * (log_pa - log_pb), torch.zeros_like(pa)).sum(dim=-1)
    kl_ba = torch.where(active_mask, pb * (log_pb - log_pa), torch.zeros_like(pb)).sum(dim=-1)
    return 0.5 * (kl_ab + kl_ba).mean()


@torch.no_grad()
def compute_calibration_metrics(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    num_choices: torch.Tensor,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute top-1 agreement, max-prob L1 error, and Expected Calibration Error (ECE)."""
    max_choices = logits.size(-1)
    slots = torch.arange(max_choices, device=logits.device).unsqueeze(0)
    active_mask = slots < num_choices.to(logits.device).unsqueeze(1)

    probs = F.softmax(logits.masked_fill(~active_mask, -1e4), dim=-1)
    targets = target_probs.to(device=logits.device, dtype=torch.float32) * active_mask.float()

    pred_top1 = probs.argmax(dim=-1)
    target_top1 = targets.argmax(dim=-1)
    top1_acc = (pred_top1 == target_top1).float().mean().item()

    # Mean L1 probability error across active slots
    l1_err = (probs - targets).abs().masked_fill(~active_mask, 0.0).sum(dim=-1).mean().item()

    # Standard confidence-binned ECE against target_top1
    confidences = probs.max(dim=-1).values
    correct = (pred_top1 == target_top1).float()
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=logits.device)
    ece = torch.tensor(0.0, device=logits.device)
    total = float(logits.size(0))
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        count = in_bin.sum().item()
        if count > 0:
            ece += (count / total) * (correct[in_bin].mean() - confidences[in_bin].mean()).abs()

    return {
        "top1_accuracy": top1_acc,
        "l1_prob_error": l1_err,
        "ece": ece.item(),
    }
