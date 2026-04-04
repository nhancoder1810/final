from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.brats import BratsConfig, get_segmentation_loaders
from src.models.networks import SegResNetEncoder, SegmentationModel
from src.training.engine import TrainConfig, train_segmentation
from src.training.losses import BraTSSegLoss
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_json
from src.utils.reproducibility import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=str)
    return p.parse_args()


def _load_encoder_weights(seg_model: SegmentationModel, pretrain_ckpt_path: str) -> None:
    ckpt = torch.load(pretrain_ckpt_path, map_location="cpu")
    ssl_encoder = SegResNetEncoder(in_channels=4, init_filters=32)
    ssl_encoder.load_state_dict(ckpt["model"]["encoder"], strict=False)

    seg_state = seg_model.state_dict()
    src_state = ssl_encoder.state_dict()
    for k in seg_state.keys():
        if "net.convInit" in k:
            alt = k.replace("net.", "backbone.")
            if alt in src_state and seg_state[k].shape == src_state[alt].shape:
                seg_state[k] = src_state[alt]
        if "net.down_layers" in k:
            alt = k.replace("net.", "backbone.")
            if alt in src_state and seg_state[k].shape == src_state[alt].shape:
                seg_state[k] = src_state[alt]
    seg_model.load_state_dict(seg_state, strict=False)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"], deterministic=cfg.get("deterministic", True))

    out_dir = Path(cfg["output"]["root"]) / cfg["output"]["exp_name"]
    ensure_dir(out_dir / "logs")
    ensure_dir(out_dir / "checkpoints")
    save_json(cfg, out_dir / "logs" / "config.json")

    dcfg = BratsConfig(
        data_root=cfg["data"]["train_root"],
        val_ratio=cfg["data"]["val_ratio"],
        test_ratio=cfg["data"]["test_ratio"],
        seed=cfg["seed"],
        roi_size=tuple(cfg["data"]["roi_size"]),
        spacing=tuple(cfg["data"]["spacing"]),
        cache_rate=cfg["data"]["cache_rate"],
        num_workers=cfg["data"]["num_workers"],
        batch_size=cfg["train"]["batch_size"],
        split_file=cfg["data"]["split_file"],
    )
    train_loader, val_loader = get_segmentation_loaders(dcfg)

    model = SegmentationModel(
        in_channels=cfg["model"]["in_channels"],
        out_channels=cfg["model"]["out_channels"],
        init_filters=cfg["model"]["init_filters"],
        dropout_prob=cfg["model"]["dropout_prob"],
    )
    _load_encoder_weights(model, cfg["pretrain"]["checkpoint"])

    criterion = BraTSSegLoss(
        dice_weight=cfg["loss"]["dice_weight"],
        bce_weight=cfg["loss"]["bce_weight"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["epochs"],
        eta_min=cfg["optim"].get("min_lr", 1e-6),
    )

    tcfg = TrainConfig(
        epochs=cfg["train"]["epochs"],
        device=cfg["train"]["device"],
        use_amp=cfg["train"]["amp"],
        output_dir=str(out_dir),
    )
    train_segmentation(model, train_loader, val_loader, criterion, optimizer, scheduler, tcfg)


if __name__ == "__main__":
    main()
