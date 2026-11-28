"""
ChestXStudio-VLM: Source-Masked Asymmetric Loss for Multi-Label CXR Vision Core
Path: execution/vision_loss.py

Research and education only. Not a medical device, not a diagnosis.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn


class SourceMaskedAsymmetricLoss(nn.Module):
    """
    Multi-label Asymmetric Loss (ASL) computed strictly in float32 with autocast
    disabled on the input device type, masked per-study/per-class (`mask` [B, C]).
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if logits.shape != targets.shape or logits.shape != mask.shape:
            raise ValueError(
                f"Shape mismatch: logits={tuple(logits.shape)}, "
                f"targets={tuple(targets.shape)}, mask={tuple(mask.shape)}"
            )

        device_type = logits.device.type
        if device_type in ("cpu", "cuda"):
            amp_ctx: contextlib.AbstractContextManager[None] = torch.amp.autocast(
                device_type=device_type,
                enabled=False,
            )
        else:
            amp_ctx = contextlib.nullcontext()

        with amp_ctx:
            logits_f = logits.float()
            targets_f = targets.float()
            mask_f = mask.float()

            p = torch.sigmoid(logits_f)
            if self.clip > 0.0:
                p_neg = (p - self.clip).clamp(min=0.0)
            else:
                p_neg = p

            pos_prob = p.clamp(min=self.eps)
            neg_prob = (1.0 - p_neg).clamp(min=self.eps)

            pos_weight = (1.0 - p).clamp(min=0.0).pow(self.gamma_pos)
            neg_weight = p_neg.clamp(min=0.0).pow(self.gamma_neg)

            pos_term = targets_f * pos_weight * torch.log(pos_prob)
            neg_term = (1.0 - targets_f) * neg_weight * torch.log(neg_prob)
            loss = -(pos_term + neg_term)

            denom = mask_f.sum().clamp(min=1.0)
            return (loss * mask_f).sum() / denom


def combined_vision_loss(
    components: dict[str, torch.Tensor],
    targets: torch.Tensor,
    mask: torch.Tensor,
    criterion: SourceMaskedAsymmetricLoss,
) -> torch.Tensor:
    """Supervises global (0.7) and spatial (0.3) heads; fused logits are not supervised separately."""
    loss_global = criterion(components["global_logits"], targets, mask)
    loss_spatial = criterion(components["spatial_logits"], targets, mask)
    return 0.7 * loss_global + 0.3 * loss_spatial
