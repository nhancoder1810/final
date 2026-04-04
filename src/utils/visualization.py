from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.utils.io import ensure_dir


def _to_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def save_case_comparison_figure(
    image: torch.Tensor,
    label: torch.Tensor,
    pred_baseline: torch.Tensor,
    pred_pretrained: torch.Tensor,
    out_path: str | Path,
    case_id: str,
) -> None:
    """
    Save one axial-slice panel:
    [FLAIR, GT_WT, Baseline_WT, Pretrained_WT]
    """
    ensure_dir(Path(out_path).parent)
    img_np = _to_np(image[0, 0])
    gt_np = _to_np(label[0, 0])
    base_np = _to_np(pred_baseline[0, 0])
    pre_np = _to_np(pred_pretrained[0, 0])

    z = img_np.shape[-1] // 2
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(img_np[:, :, z], cmap="gray")
    axes[0].set_title("FLAIR")
    axes[1].imshow(gt_np[:, :, z], cmap="viridis")
    axes[1].set_title("GT WT")
    axes[2].imshow(base_np[:, :, z], cmap="viridis")
    axes[2].set_title("Baseline WT")
    axes[3].imshow(pre_np[:, :, z], cmap="viridis")
    axes[3].set_title("Pretrained WT")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Case: {case_id}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
