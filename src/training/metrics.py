from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance


def dice_per_channel(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    dims = tuple(range(2, pred.ndim))
    inter = (pred * target).sum(dim=dims)
    den = pred.sum(dim=dims) + target.sum(dim=dims)
    dice = (2 * inter + eps) / (den + eps)
    return dice


def segmentation_metrics_from_logits(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    probs = torch.sigmoid(logits)
    pred = (probs > threshold).float()
    dice = dice_per_channel(pred, target).mean(dim=0).detach().cpu().numpy()

    hd95_channels = []
    for c in range(target.shape[1]):
        p = pred[:, c : c + 1]
        t = target[:, c : c + 1]
        hd = compute_hausdorff_distance(p, t, percentile=95.0, include_background=True)
        hd_val = hd.detach().cpu().numpy()
        hd95_channels.append(float(np.nanmean(hd_val)))

    return {
        "dice_wt": float(dice[0]),
        "dice_tc": float(dice[1]),
        "dice_et": float(dice[2]),
        "dice_mean": float(np.mean(dice)),
        "hd95_wt": float(hd95_channels[0]),
        "hd95_tc": float(hd95_channels[1]),
        "hd95_et": float(hd95_channels[2]),
        "hd95_mean": float(np.mean(hd95_channels)),
    }
