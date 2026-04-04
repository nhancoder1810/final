from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple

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
    test_ratio: float
    seed: int
    roi_size: Tuple[int, int, int]
    spacing: Tuple[float, float, float]
    cache_rate: float
    num_workers: int
    batch_size: int
    split_file: str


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


def _build_split(cases: List[Dict[str, str]], val_ratio: float, test_ratio: float, seed: int) -> Dict[str, List[str]]:
    if val_ratio <= 0.0 or test_ratio <= 0.0:
        raise ValueError("Both val_ratio and test_ratio must be > 0 for paper-style train/val/test split.")
    if (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")

    ids = [c["id"] for c in cases]
    train_val_ids, test_ids = train_test_split(ids, test_size=test_ratio, random_state=seed, shuffle=True)
    val_ratio_in_train_val = val_ratio / (1.0 - test_ratio)
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=val_ratio_in_train_val,
        random_state=seed,
        shuffle=True,
    )
    return {"train": sorted(train_ids), "val": sorted(val_ids), "test": sorted(test_ids)}


def _load_or_create_split(cases: List[Dict[str, str]], cfg: BratsConfig) -> Dict[str, List[str]]:
    split_path = Path(cfg.split_file)
    case_ids = {c["id"] for c in cases}

    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            split = json.load(f)
        for key in ("train", "val", "test"):
            if key not in split:
                raise ValueError(f"Split file missing key '{key}': {split_path}")
            unknown = set(split[key]) - case_ids
            if unknown:
                raise ValueError(f"Split file contains unknown case ids: {sorted(list(unknown))[:5]}")
        return split

    split = _build_split(cases, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": cfg.seed,
                "val_ratio": cfg.val_ratio,
                "test_ratio": cfg.test_ratio,
                "n_cases": len(cases),
                "train": split["train"],
                "val": split["val"],
                "test": split["test"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return split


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
    split = _load_or_create_split(cases, cfg)
    case_map = {c["id"]: c for c in cases}
    train_cases = [case_map[i] for i in split["train"]]
    val_cases = [case_map[i] for i in split["val"]]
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


def get_segmentation_test_loader(cfg: BratsConfig):
    cases = _collect_cases(cfg.data_root)
    split = _load_or_create_split(cases, cfg)
    case_map = {c["id"]: c for c in cases}
    test_cases = [case_map[i] for i in split["test"]]
    test_items = [_to_monai_item(c) for c in test_cases]

    test_ds = CacheDataset(
        data=test_items,
        transform=_seg_val_transforms(cfg),
        cache_rate=cfg.cache_rate,
        num_workers=cfg.num_workers,
    )
    return DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)


class BraTSSSLDataset(CacheDataset):
    pass


def get_ssl_loader(cfg: BratsConfig):
    from monai.transforms import RandAdjustContrastd, RandGaussianNoised

    cases = _collect_cases(cfg.data_root)
    split = _load_or_create_split(cases, cfg)
    case_map = {c["id"]: c for c in cases}
    train_cases = [case_map[i] for i in split["train"]]
    items = [{"id": c["id"], "image": [c[m] for m in MODALITIES]} for c in train_cases]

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
