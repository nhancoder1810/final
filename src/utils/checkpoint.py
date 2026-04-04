from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.utils.io import ensure_dir


class CheckpointManager:
    def __init__(self, directory: str | Path, monitor: str = "val_dice", mode: str = "max") -> None:
        self.directory = ensure_dir(directory)
        self.monitor = monitor
        self.mode = mode
        self.best_score: Optional[float] = None

    def _is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score
        return score < self.best_score

    def save(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        metrics: Dict[str, float],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "metrics": metrics,
            "extra": extra or {},
        }
        last_path = self.directory / "last.pt"
        torch.save(state, last_path)

        if self.monitor in metrics:
            score = float(metrics[self.monitor])
            if self._is_better(score):
                self.best_score = score
                best_path = self.directory / "best.pt"
                torch.save(state, best_path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt and ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
