"""IoU-aligned composite loss for Version 8.

    main      = CE_w * weighted CE + FT_w * Focal-Tversky + LOV_w * Lovasz-Softmax
    total     = main
              + AUX_w      * (weighted CE + Focal-Tversky) on the 1/4-resolution logits
              + BOUNDARY_w * (BCE + Dice) on the boundary head

Every term takes RAW LOGITS (softmax / sigmoid are applied inside) and casts
them to float32, so the loss is computed in full precision even when the
forward pass ran under fp16 autocast. Class weights are indexed
[0 = background, 1 = flood].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalTverskyLoss(nn.Module):
    """(1 - TI)^gamma with TI = TP / (TP + alpha * FP + beta * FN) for the flood class.

    Soft counts are pooled over the whole batch, which matches how the epoch
    metrics are computed (global counts) and avoids the noisy per-tile index
    of tiles that contain no flood at all.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, gamma: float = 0.75, smooth: float = 1.0):
        super().__init__()
        if not (0.0 <= alpha <= 1.0 and 0.0 <= beta <= 1.0):
            raise ValueError(f"alpha and beta must be in [0, 1]; got alpha={alpha}, beta={beta}")
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        flood_probability = torch.softmax(logits.float(), dim=1)[:, 1]     # (B, H, W)
        flood_target = (targets == 1).float()                               # (B, H, W)
        true_positive = (flood_probability * flood_target).sum()
        false_positive = (flood_probability * (1.0 - flood_target)).sum()
        false_negative = ((1.0 - flood_probability) * flood_target).sum()
        tversky = (true_positive + self.smooth) / (
            true_positive + self.alpha * false_positive + self.beta * false_negative + self.smooth
        )
        return (1.0 - tversky).clamp_min(1e-7).pow(self.gamma)


def lovasz_gradient(sorted_ground_truth: torch.Tensor) -> torch.Tensor:
    """Gradient of the Lovasz extension of the Jaccard loss (Berman et al., 2018)."""
    total = sorted_ground_truth.sum()
    intersection = total - sorted_ground_truth.cumsum(0)
    union = total + (1.0 - sorted_ground_truth).cumsum(0)
    jaccard = 1.0 - intersection / union
    if sorted_ground_truth.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


class LovaszSoftmaxLoss(nn.Module):
    """Lovasz-Softmax: a convex surrogate that directly optimises per-class IoU.

    Computed over the whole batch and averaged over the classes present in it,
    so it is the surrogate of mIoU (flood IoU + background IoU) / 2.
    """

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits.float(), dim=1)                # (B, C, H, W)
        classes = probabilities.shape[1]
        probabilities = probabilities.permute(0, 2, 3, 1).reshape(-1, classes)  # (B*H*W, C)
        labels = targets.reshape(-1)                                         # (B*H*W,)
        losses = []
        for class_index in range(classes):
            foreground = (labels == class_index).float()
            if foreground.sum() == 0:
                continue
            errors = (foreground - probabilities[:, class_index]).abs()
            sorted_errors, order = torch.sort(errors, dim=0, descending=True)
            losses.append(torch.dot(sorted_errors, lovasz_gradient(foreground[order])))
        if not losses:
            return probabilities.sum() * 0.0
        return torch.stack(losses).mean()


def boundary_target(targets: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Morphological flood boundary (dilation - erosion) as a (B, 1, H, W) float map."""
    mask = (targets == 1).float().unsqueeze(1)                              # (B, 1, H, W)
    padding = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)
    eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
    return (dilated - eroded > 0).float()


class BoundaryLoss(nn.Module):
    """BCE + Dice on a dedicated boundary-prediction head."""

    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, boundary_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        boundary_logits = boundary_logits.float()                           # (B, 1, H, W)
        target = boundary_target(targets, self.kernel_size)                 # (B, 1, H, W)
        bce = F.binary_cross_entropy_with_logits(boundary_logits, target)
        probability = torch.sigmoid(boundary_logits)
        intersection = (probability * target).sum()
        dice = 1.0 - (2.0 * intersection + 1.0) / (probability.sum() + target.sum() + 1.0)
        return bce + dice


class FloodCompositeLoss(nn.Module):
    """Weighted CE + Focal-Tversky + Lovasz-Softmax with auxiliary supervision.

    ``forward`` accepts either a plain logits tensor (B, 2, H, W) -- used for
    validation / test, where it returns the main term only -- or the training
    dictionary ``{"main", "aux_logits", "boundary_logits"}``.
    """

    def __init__(
        self,
        class_weights: torch.Tensor,
        ce_weight: float = 1.0,
        focal_tversky_weight: float = 0.5,
        lovasz_weight: float = 0.5,
        tversky_alpha: float = 0.5,
        tversky_beta: float = 0.5,
        focal_tversky_gamma: float = 0.75,
        aux_weight: float = 0.3,
        boundary_weight: float = 0.1,
        boundary_kernel_size: int = 3,
    ):
        super().__init__()
        self.register_buffer("class_weights", class_weights.float())      # [background, flood]
        self.ce_weight = ce_weight
        self.focal_tversky_weight = focal_tversky_weight
        self.lovasz_weight = lovasz_weight
        self.aux_weight = aux_weight
        self.boundary_weight = boundary_weight
        self.focal_tversky = FocalTverskyLoss(tversky_alpha, tversky_beta, focal_tversky_gamma)
        self.lovasz = LovaszSoftmaxLoss()
        self.boundary = BoundaryLoss(boundary_kernel_size)

    def main_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """The term that is comparable between training and validation."""
        logits = logits.float()                                             # (B, 2, H, W) raw logits
        loss = self.ce_weight * F.cross_entropy(logits, targets, weight=self.class_weights)
        if self.focal_tversky_weight > 0:
            loss = loss + self.focal_tversky_weight * self.focal_tversky(logits, targets)
        if self.lovasz_weight > 0:
            loss = loss + self.lovasz_weight * self.lovasz(logits, targets)
        return loss

    def auxiliary_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        return (
            F.cross_entropy(logits, targets, weight=self.class_weights)
            + self.focal_tversky_weight * self.focal_tversky(logits, targets)
        )

    def forward(self, prediction, targets: torch.Tensor, return_components: bool = False):
        if isinstance(prediction, torch.Tensor):
            main = self.main_loss(prediction, targets)
            return (main, {"main": main.detach()}) if return_components else main

        main = self.main_loss(prediction["main"], targets)
        total = main
        components = {"main": main.detach()}
        # A head whose weight is 0 still contributes a zero-valued term, so every
        # parameter keeps a gradient and DDP (find_unused_parameters=False) stays valid.
        aux_logits = prediction.get("aux_logits")
        if aux_logits is not None:
            # A single tensor (Version 7) or a list of deep-supervision heads (UNet++ top row X01 .. X04).
            heads = list(aux_logits) if isinstance(aux_logits, (list, tuple)) else [aux_logits]
            if self.aux_weight > 0:
                auxiliary = sum(self.auxiliary_loss(head, targets) for head in heads) / len(heads)
                total = total + self.aux_weight * auxiliary
                components["aux"] = auxiliary.detach()
            else:
                total = total + sum(head.float().sum() for head in heads) * 0.0
        boundary_logits = prediction.get("boundary_logits")
        if boundary_logits is not None:
            if self.boundary_weight > 0:
                boundary = self.boundary(boundary_logits, targets)
                total = total + self.boundary_weight * boundary
                components["boundary"] = boundary.detach()
            else:
                total = total + boundary_logits.float().sum() * 0.0
        return (total, components) if return_components else total
