from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.brats import BratsConfig, convert_brats_label_to_regions, get_segmentation_test_loader
from src.models.networks import SegmentationModel
from src.training.metrics import segmentation_metrics_from_logits
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_json
from src.utils.visualization import save_case_comparison_figure


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=str)
    return p.parse_args()


def _load_model(model: SegmentationModel, ckpt_path: str, device: torch.device) -> SegmentationModel:
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def _label_to_region_tensor(label: torch.Tensor) -> torch.Tensor:
    out = []
    for i in range(label.shape[0]):
        arr = label[i, 0].detach().cpu().numpy().astype(np.int64)
        out.append(convert_brats_label_to_regions(arr))
    return torch.from_numpy(np.stack(out, axis=0)).float()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device(cfg["device"])

    dcfg = BratsConfig(
        data_root=cfg["data"]["train_root"],
        val_ratio=cfg["data"]["val_ratio"],
        test_ratio=cfg["data"]["test_ratio"],
        seed=cfg["seed"],
        roi_size=tuple(cfg["data"]["roi_size"]),
        spacing=tuple(cfg["data"]["spacing"]),
        cache_rate=cfg["data"]["cache_rate"],
        num_workers=cfg["data"]["num_workers"],
        batch_size=1,
        split_file=cfg["data"]["split_file"],
    )
    test_loader = get_segmentation_test_loader(dcfg)

    model_base = _load_model(
        SegmentationModel(
            in_channels=cfg["model"]["in_channels"],
            out_channels=cfg["model"]["out_channels"],
            init_filters=cfg["model"]["init_filters"],
            dropout_prob=cfg["model"]["dropout_prob"],
        ),
        cfg["baseline_ckpt"],
        device,
    )
    model_pre = _load_model(
        SegmentationModel(
            in_channels=cfg["model"]["in_channels"],
            out_channels=cfg["model"]["out_channels"],
            init_filters=cfg["model"]["init_filters"],
            dropout_prob=cfg["model"]["dropout_prob"],
        ),
        cfg["pretrained_ckpt"],
        device,
    )

    rows = []
    fig_dir = ensure_dir(Path(cfg["output_dir"]) / "figures")
    with torch.no_grad():
        for idx, batch in enumerate(test_loader):
            image = batch["image"].to(device)
            label = _label_to_region_tensor(batch["label"]).to(device)
            logits_base = model_base(image)
            logits_pre = model_pre(image)
            met_base = segmentation_metrics_from_logits(logits_base, label)
            met_pre = segmentation_metrics_from_logits(logits_pre, label)
            case_id = batch["id"][0] if isinstance(batch["id"], list) else f"case_{idx:04d}"

            rows.append(
                {
                    "case_id": case_id,
                    "base_dice_mean": met_base["dice_mean"],
                    "pre_dice_mean": met_pre["dice_mean"],
                    "base_hd95_mean": met_base["hd95_mean"],
                    "pre_hd95_mean": met_pre["hd95_mean"],
                }
            )

            pb = (torch.sigmoid(logits_base) > 0.5).float()
            pp = (torch.sigmoid(logits_pre) > 0.5).float()
            save_case_comparison_figure(
                image=image[:, :1],
                label=label[:, :1],
                pred_baseline=pb[:, :1],
                pred_pretrained=pp[:, :1],
                out_path=fig_dir / f"{case_id}.png",
                case_id=case_id,
            )

    df = pd.DataFrame(rows)
    out_dir = ensure_dir(cfg["output_dir"])
    csv_path = out_dir / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)

    summary = {
        "evaluation_split": "test",
        "n_cases": int(len(df)),
        "baseline_dice_mean": float(df["base_dice_mean"].mean()),
        "pretrained_dice_mean": float(df["pre_dice_mean"].mean()),
        "baseline_hd95_mean": float(df["base_hd95_mean"].mean()),
        "pretrained_hd95_mean": float(df["pre_hd95_mean"].mean()),
        "dice_gain_pre_minus_base": float(df["pre_dice_mean"].mean() - df["base_dice_mean"].mean()),
    }
    save_json(summary, Path(out_dir) / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
