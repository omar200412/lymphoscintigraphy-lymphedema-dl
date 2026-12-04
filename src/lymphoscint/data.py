"""Data loading, DICOM/PNG preprocessing, patient-grouped stratified splitting, and transforms."""

from __future__ import annotations

from pathlib import Path
import random
import numpy as np
import pandas as pd
import pydicom
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from sklearn.model_selection import StratifiedGroupKFold

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate metadata.csv."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"image_id", "file", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("metadata.csv is empty")

    if df["image_id"].isna().any() or df["file"].isna().any() or df["label"].isna().any():
        raise ValueError("metadata.csv contains null values in required columns (image_id, file, label)")

    df = df.copy()
    df["image_id"] = df["image_id"].astype(str).str.strip()
    if (df["image_id"] == "").any():
        raise ValueError("metadata.csv contains empty image_id values")
    if df["image_id"].duplicated().any():
        dups = df.loc[df["image_id"].duplicated(), "image_id"].tolist()
        raise ValueError(f"Duplicate image_id values in metadata.csv: {dups}")

    # Validate binary labels strictly in {0, 1}
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Labels must be binary {{0, 1}}, got: {sorted(df['label'].unique().tolist())}")
    df["label"] = df["label"].astype(int)

    if "patient_id" not in df.columns:
        df["patient_id"] = df["image_id"]
    else:
        pid = df["patient_id"].fillna("").astype(str).str.strip()
        df["patient_id"] = np.where(pid == "", df["image_id"], pid)

    base_dir = csv_path.parent
    resolved_paths = []
    for rel in df["file"].astype(str):
        p = Path(rel)
        full = p if p.is_absolute() else (base_dir / p)
        if not full.exists():
            raise FileNotFoundError(f"Image file referenced in metadata.csv does not exist: {full}")
        resolved_paths.append(str(full.resolve()))
    df["resolved_path"] = resolved_paths
    return df.reset_index(drop=True)


def _border_fill_value(arr_2d: np.ndarray) -> int:
    """Estimate background intensity from outer 2-pixel border median."""
    h, w = arr_2d.shape
    if h < 4 or w < 4:
        return int(np.median(arr_2d))
    border = np.concatenate([
        arr_2d[:2, :].ravel(),
        arr_2d[-2:, :].ravel(),
        arr_2d[2:-2, :2].ravel(),
        arr_2d[2:-2, -2:].ravel(),
    ])
    return int(np.clip(np.median(border), 0, 255))


def load_raw_grayscale(path: str | Path) -> Image.Image:
    """Load PNG/JPG/TIFF or DICOM image into an 8-bit grayscale PIL Image."""
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        if arr.ndim > 2:
            arr = arr[0] if arr.shape[0] <= 4 else arr.mean(axis=-1)
        lo, hi = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
        else:
            arr = np.zeros_like(arr)
        return Image.fromarray(arr.astype(np.uint8), mode="L")

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("L")


def pad_and_resize_rgb(gray_img: Image.Image, size: int = IMAGE_SIZE) -> tuple[Image.Image, int]:
    """Pad grayscale image to square with border median, resize to `size`, and replicate to 3-ch RGB."""
    arr = np.asarray(gray_img, dtype=np.uint8)
    fill = _border_fill_value(arr)
    w, h = gray_img.size
    side = max(w, h)
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    padded = ImageOps.expand(gray_img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill)
    resized = padded.resize((size, size), resample=Image.Resampling.BILINEAR)
    return resized.convert("RGB"), fill


class ControlledScintigraphyTransform:
    """Anatomy-preserving preprocessing and optional controlled training augmentation."""

    def __init__(self, augment: bool = False, image_size: int = IMAGE_SIZE, allow_hflip: bool = False):
        self.augment = bool(augment)
        self.image_size = int(image_size)
        self.allow_hflip = bool(allow_hflip)
        self.color_jitter = transforms.ColorJitter(brightness=0.10, contrast=0.10)
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __call__(self, gray_img: Image.Image) -> torch.Tensor:
        rgb, fill = pad_and_resize_rgb(gray_img, size=self.image_size)
        if self.augment:
            angle = random.uniform(-10.0, 10.0)
            scale = random.uniform(0.90, 1.10)
            max_dx = 0.03 * self.image_size
            tx = random.uniform(-max_dx, max_dx)
            ty = random.uniform(-max_dx, max_dx)
            rgb = TF.affine(
                rgb,
                angle=angle,
                translate=[tx, ty],
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=[fill, fill, fill],
            )
            if self.allow_hflip and random.random() < 0.5:
                rgb = TF.hflip(rgb)
            rgb = self.color_jitter(rgb)

        tensor = TF.to_tensor(rgb)
        return self.normalize(tensor)


def get_transforms(
    augment: bool = False,
    image_size: int = IMAGE_SIZE,
    allow_hflip: bool = False,
) -> ControlledScintigraphyTransform:
    """Return deterministic evaluation transform or controlled training augmentation transform."""
    return ControlledScintigraphyTransform(augment=augment, image_size=image_size, allow_hflip=allow_hflip)


class LymphoscintDataset(Dataset):
    """PyTorch dataset yielding (tensor, label, image_id)."""

    def __init__(self, df: pd.DataFrame, transform: ControlledScintigraphyTransform | None = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform if transform is not None else get_transforms(augment=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        gray = load_raw_grayscale(row["resolved_path"])
        x = self.transform(gray)
        y = int(row["label"])
        return x, y, str(row["image_id"])


def make_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Create patient-grouped stratified K-fold splits with strict leakage assertions."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    counts = df["label"].value_counts().to_dict()
    for cls in (0, 1):
        if counts.get(cls, 0) < n_splits:
            raise ValueError(
                f"Class {cls} has {counts.get(cls, 0)} samples, fewer than n_splits={n_splits}."
            )

    # Shuffle row order deterministically per seed before StratifiedGroupKFold
    perm = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    seen_test_ids: list[str] = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        sgkf.split(perm, perm["label"].values, groups=perm["patient_id"].values)
    ):
        train_df = perm.iloc[train_idx].reset_index(drop=True)
        test_df = perm.iloc[test_idx].reset_index(drop=True)

        # Strict patient-level leakage check
        overlap = set(train_df["patient_id"]) & set(test_df["patient_id"])
        if overlap:
            raise RuntimeError(f"Patient leakage detected in fold {fold_idx}: {overlap}")

        if set(train_df["label"].unique()) != {0, 1}:
            raise RuntimeError(f"Fold {fold_idx} training split missing a class.")
        if set(test_df["label"].unique()) != {0, 1}:
            raise RuntimeError(f"Fold {fold_idx} test split missing a class.")

        seen_test_ids.extend(test_df["image_id"].tolist())
        folds.append((train_df, test_df))

    if len(seen_test_ids) != len(df) or set(seen_test_ids) != set(df["image_id"]):
        raise RuntimeError("Out-of-fold test splits do not partition all images exactly once.")

    return folds
