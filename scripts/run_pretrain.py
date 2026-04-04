from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.brats import BratsConfig, get_ssl_loader
from src.models.networks import ProjectionHead, infer_encoder_out_dim
from src.training.engine import pretrain_contrastive
from src.training.losses import nt_xent_loss
from src.utils.config import load_config
from src.utils.io import ensure_dir, save_json
from src.utils.reproducibility import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=str)
    return p.parse_args()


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
    loader = get_ssl_loader(dcfg)

    device = torch.device(cfg["train"]["device"])
    encoder, feat_dim = infer_encoder_out_dim(device=device, in_channels=cfg["model"]["in_channels"], init_filters=cfg["model"]["init_filters"])
    projector = ProjectionHead(
        in_dim=feat_dim,
        hidden_dim=cfg["ssl"]["proj_hidden_dim"],
        out_dim=cfg["ssl"]["proj_out_dim"],
    )
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["epochs"],
        eta_min=cfg["optim"].get("min_lr", 1e-6),
    )

    pretrain_contrastive(
        encoder=encoder,
        projector=projector,
        loader=loader,
        criterion=lambda z1, z2: nt_xent_loss(z1, z2, temperature=cfg["ssl"]["temperature"]),
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=cfg["train"]["epochs"],
        device=cfg["train"]["device"],
        use_amp=cfg["train"]["amp"],
        output_dir=str(out_dir),
    )


if __name__ == "__main__":
    main()
