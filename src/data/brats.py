from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    ResizeWithPadOrCropd,
    Spacingd,
)
from sklearn.model_selection import train_test_split


MODALITIES = ("flair", "t1", "t1ce", "t2")


@dataclass
class BratsConfig:
    data_root: str
    val_ratio: float
    seed: int
    roi_size: Tuple[int, int, int]
    spacing: Tuple[float, float, float]
    cache_rate: float
    num_workers: int
    batch_size: int


def _collect_cases(data_root: str) -> List[Dict[str, str]]:
    root = Path(data_root)
    cases: List[Dict[str, str]] = []
    for case_dir in sorted(root.glob("BraTS20_Training_*")):
        case_id = case_dir.name
        entry = {"id": case_id}
        ok = True
        for m in MODALITIES:
            p = case_dir / f"{case_id}_{m}.nii.gz"
            if not p.exists():
                ok = False
                break
            entry[m] = str(p)
        seg = case_dir / f"{case_id}_seg.nii.gz"
        if not seg.exists():
            ok = False
        else:
            entry["seg"] = str(seg)
        if ok:
            cases.append(entry)
    if not cases:
        raise FileNotFoundError(f"No BraTS20 cases found in {data_root}")
    return cases


def _to_monai_item(case: Dict[str, str]) -> Dict[str, str | List[str]]:
    return {"id": case["id"], "image": [case[m] for m in MODALITIES], "label": case["seg"]}


def _seg_train_transforms(cfg: BratsConfig):
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=cfg.spacing, mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            RandSpatialCropd(keys=["image", "label"], roi_size=cfg.roi_size, random_size=False),
            RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
            RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
            RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.5),
            RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def _seg_val_transforms(cfg: BratsConfig):
    return Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=cfg.spacing, mode=("bilinear", "nearest")),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=cfg.roi_size),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def get_segmentation_loaders(cfg: BratsConfig):
    cases = _collect_cases(cfg.data_root)
    train_cases, val_cases = train_test_split(cases, test_size=cfg.val_ratio, random_state=cfg.seed, shuffle=True)
    train_items = [_to_monai_item(c) for c in train_cases]
    val_items = [_to_monai_item(c) for c in val_cases]

    train_ds = CacheDataset(
        data=train_items,
        transform=_seg_train_transforms(cfg),
        cache_rate=cfg.cache_rate,
        num_workers=cfg.num_workers,
    )
    val_ds = CacheDataset(
        data=val_items,
        transform=_seg_val_transforms(cfg),
        cache_rate=cfg.cache_rate,
        num_workers=cfg.num_workers,
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    return train_loader, val_loader


class BraTSSSLDataset(CacheDataset):
    pass


def get_ssl_loader(cfg: BratsConfig):
    from monai.transforms import RandAdjustContrastd, RandGaussianNoised

    cases = _collect_cases(cfg.data_root)
    items = [{"id": c["id"], "image": [c[m] for m in MODALITIES]} for c in cases]

    base = [
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=cfg.spacing, mode=("bilinear",)),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        RandSpatialCropd(keys=["image"], roi_size=cfg.roi_size, random_size=False),
    ]

    def view_aug():
        return [
            RandFlipd(keys=["image"], spatial_axis=0, prob=0.5),
            RandFlipd(keys=["image"], spatial_axis=1, prob=0.5),
            RandFlipd(keys=["image"], spatial_axis=2, prob=0.5),
            RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.8),
            RandShiftIntensityd(keys=["image"], offsets=0.15, prob=0.8),
            RandGaussianNoised(keys=["image"], prob=0.5, mean=0.0, std=0.05),
            RandAdjustContrastd(keys=["image"], prob=0.5, gamma=(0.7, 1.5)),
        ]

    class SSLPairTransform:
        def __init__(self):
            self.t1 = Compose(base + view_aug() + [EnsureTyped(keys=["image"])])
            self.t2 = Compose(base + view_aug() + [EnsureTyped(keys=["image"])])

        def __call__(self, data):
            d1 = self.t1(dict(data))
            d2 = self.t2(dict(data))
            return {"id": data["id"], "view1": d1["image"], "view2": d2["image"]}

    ds = BraTSSSLDataset(
        data=items,
        transform=SSLPairTransform(),
        cache_rate=cfg.cache_rate,
        num_workers=cfg.num_workers,
    )
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)


def convert_brats_label_to_regions(label: np.ndarray) -> np.ndarray:
    """
    Convert BraTS labels (0,1,2,4) to 3 channels:
    - WT = {1,2,4}
    - TC = {1,4}
    - ET = {4}
    """
    wt = np.isin(label, [1, 2, 4]).astype(np.float32)
    tc = np.isin(label, [1, 4]).astype(np.float32)
    et = (label == 4).astype(np.float32)
    return np.stack([wt, tc, et], axis=0)
