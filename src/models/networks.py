from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from monai.networks.nets import SegResNet


class SegmentationModel(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 3, init_filters: int = 32, dropout_prob: float = 0.2):
        super().__init__()
        self.net = SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            dropout_prob=dropout_prob,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SegResNetEncoder(nn.Module):
    def __init__(self, in_channels: int = 4, init_filters: int = 32):
        super().__init__()
        self.backbone = SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=3,
            init_filters=init_filters,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            dropout_prob=0.0,
        )
        self.gap = nn.AdaptiveAvgPool3d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.convInit(x)
        for down in self.backbone.down_layers:
            x = down(x)
        return self.gap(x).flatten(1)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        return F.normalize(x, dim=1)


def infer_encoder_out_dim(device: torch.device, in_channels: int = 4, init_filters: int = 32) -> Tuple[SegResNetEncoder, int]:
    encoder = SegResNetEncoder(in_channels=in_channels, init_filters=init_filters).to(device)
    with torch.no_grad():
        dummy = torch.randn(1, in_channels, 96, 96, 96, device=device)
        out = encoder(dummy)
    return encoder, int(out.shape[1])
