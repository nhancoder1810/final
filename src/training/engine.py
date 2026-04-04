from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.data.brats import convert_brats_label_to_regions
from src.training.metrics import segmentation_metrics_from_logits
from src.utils.checkpoint import CheckpointManager
from src.utils.logging import CSVLogger


@dataclass
class TrainConfig:
    epochs: int
    device: str
    use_amp: bool
    output_dir: str


def _label_to_tensor(label: torch.Tensor) -> torch.Tensor:
    b = label.shape[0]
    out = []
    for i in range(b):
        arr = label[i, 0].detach().cpu().numpy().astype(np.int64)
        out.append(convert_brats_label_to_regions(arr))
    return torch.from_numpy(np.stack(out, axis=0)).float()


def train_segmentation(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    cfg: TrainConfig,
):
    device = torch.device(cfg.device)
    model.to(device)
    scaler = GradScaler(enabled=cfg.use_amp)
    output_dir = Path(cfg.output_dir)
    ckpt_mgr = CheckpointManager(output_dir / "checkpoints", monitor="val_dice_mean", mode="max")
    logger = CSVLogger(
        output_dir / "logs" / "train_log.csv",
        [
            "epoch",
            "train_loss",
            "val_loss",
            "val_dice_wt",
            "val_dice_tc",
            "val_dice_et",
            "val_dice_mean",
            "val_hd95_mean",
        ],
    )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Train {epoch}/{cfg.epochs}", leave=False)
        for batch in pbar:
            image = batch["image"].to(device)
            label = _label_to_tensor(batch["label"]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=cfg.use_amp):
                logits = model(image)
                loss = criterion(logits, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())
            pbar.set_postfix(loss=float(np.mean(train_losses)))

        model.eval()
        val_losses = []
        all_metrics = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val {epoch}/{cfg.epochs}", leave=False):
                image = batch["image"].to(device)
                label = _label_to_tensor(batch["label"]).to(device)
                with autocast(enabled=cfg.use_amp):
                    logits = model(image)
                    loss = criterion(logits, label)
                val_losses.append(loss.item())
                all_metrics.append(segmentation_metrics_from_logits(logits, label))

        avg_metrics: Dict[str, float] = {}
        metric_keys = all_metrics[0].keys()
        for k in metric_keys:
            avg_metrics[f"val_{k}"] = float(np.mean([m[k] for m in all_metrics]))

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "val_dice_wt": avg_metrics["val_dice_wt"],
            "val_dice_tc": avg_metrics["val_dice_tc"],
            "val_dice_et": avg_metrics["val_dice_et"],
            "val_dice_mean": avg_metrics["val_dice_mean"],
            "val_hd95_mean": avg_metrics["val_hd95_mean"],
        }
        logger.log(row)

        if scheduler is not None:
            scheduler.step()

        ckpt_mgr.save(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            metrics=row,
        )


def pretrain_contrastive(
    encoder: torch.nn.Module,
    projector: torch.nn.Module,
    loader,
    criterion,
    optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epochs: int,
    device: str,
    use_amp: bool,
    output_dir: str,
):
    device_t = torch.device(device)
    encoder.to(device_t)
    projector.to(device_t)
    scaler = GradScaler(enabled=use_amp)
    output_dir = Path(output_dir)
    ckpt_mgr = CheckpointManager(output_dir / "checkpoints", monitor="ssl_loss", mode="min")
    logger = CSVLogger(output_dir / "logs" / "ssl_log.csv", ["epoch", "ssl_loss"])

    params = list(encoder.parameters()) + list(projector.parameters())
    for epoch in range(1, epochs + 1):
        encoder.train()
        projector.train()
        losses = []
        for batch in tqdm(loader, desc=f"SSL {epoch}/{epochs}", leave=False):
            v1 = batch["view1"].to(device_t)
            v2 = batch["view2"].to(device_t)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                h1 = encoder(v1)
                h2 = encoder(v2)
                z1 = projector(h1)
                z2 = projector(h2)
                loss = criterion(z1, z2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())

        ssl_loss = float(np.mean(losses))
        logger.log({"epoch": epoch, "ssl_loss": ssl_loss})
        if scheduler is not None:
            scheduler.step()

        state = {
            "model": {
                "encoder": encoder.state_dict(),
                "projector": projector.state_dict(),
            },
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "metrics": {"ssl_loss": ssl_loss},
            "n_params": sum(p.numel() for p in params),
        }
        torch.save(state, output_dir / "checkpoints" / "last.pt")
        if ckpt_mgr._is_better(ssl_loss):
            ckpt_mgr.best_score = ssl_loss
            torch.save(state, output_dir / "checkpoints" / "best.pt")
