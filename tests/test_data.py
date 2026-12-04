"""Tests for metadata validation, patient-grouped stratified splitting, transforms, and PNG/DICOM loading."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import pytest
import torch

from lymphoscint.data import (
    IMAGE_SIZE,
    LymphoscintDataset,
    get_transforms,
    load_metadata,
    load_raw_grayscale,
    make_folds,
)
from scripts.make_synthetic_data import generate_synthetic_dataset


def _write_test_dicom(path: Path, pixels: np.ndarray, monochrome1: bool = False) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = generate_uid()
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "NM"
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1" if monochrome1 else "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_folds_50_10_exact_sizes_and_no_leakage(tmp_path: Path) -> None:
    meta_path = generate_synthetic_dataset(tmp_path, n_pos=50, n_neg=10, seed=99)
    df = load_metadata(meta_path)
    assert len(df) == 60

    folds = make_folds(df, n_splits=5, seed=0)
    assert len(folds) == 5

    tested_ids = []
    for train_df, test_df in folds:
        assert len(train_df) == 48
        assert len(test_df) == 12
        assert int((test_df["label"] == 1).sum()) == 10
        assert int((test_df["label"] == 0).sum()) == 2
        assert (set(train_df["patient_id"]) & set(test_df["patient_id"])) == set()
        tested_ids.extend(test_df["image_id"].tolist())

    assert len(tested_ids) == 60
    assert len(set(tested_ids)) == 60


def test_multi_image_patient_never_leaks_across_folds(tmp_path: Path) -> None:
    meta_path = generate_synthetic_dataset(tmp_path, n_pos=50, n_neg=10, seed=11)
    df = pd.read_csv(meta_path)
    # Pair consecutive images within same class into 2-image patient clusters (25 pos patients + 5 neg patients)
    df["patient_id"] = [f"GRP_{i // 2:02d}" for i in range(len(df))]
    df.to_csv(meta_path, index=False)

    loaded = load_metadata(meta_path)
    folds = make_folds(loaded, n_splits=5, seed=3)
    for train_df, test_df in folds:
        assert (set(train_df["patient_id"]) & set(test_df["patient_id"])) == set()


def test_metadata_validation_errors(tmp_path: Path) -> None:
    meta_path = generate_synthetic_dataset(tmp_path, n_pos=10, n_neg=5, seed=1)
    df = pd.read_csv(meta_path)

    # Invalid label
    bad_lbl = df.copy()
    bad_lbl.loc[0, "label"] = 2
    bad_lbl_p = tmp_path / "bad_lbl.csv"
    bad_lbl.to_csv(bad_lbl_p, index=False)
    with pytest.raises(ValueError, match="binary"):
        load_metadata(bad_lbl_p)

    # Duplicate image_id
    dup = df.copy()
    dup.loc[1, "image_id"] = dup.loc[0, "image_id"]
    dup_p = tmp_path / "dup.csv"
    dup.to_csv(dup_p, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_metadata(dup_p)

    # Missing image file
    miss = df.copy()
    miss.loc[0, "file"] = "images/does_not_exist.png"
    miss_p = tmp_path / "miss.csv"
    miss.to_csv(miss_p, index=False)
    with pytest.raises(FileNotFoundError):
        load_metadata(miss_p)


def test_transforms_train_vs_eval_and_dicom_png_parity(tmp_path: Path) -> None:
    meta_path = generate_synthetic_dataset(tmp_path, n_pos=6, n_neg=6, seed=5)
    df = load_metadata(meta_path)

    eval_ds = LymphoscintDataset(df, transform=get_transforms(augment=False))
    train_ds = LymphoscintDataset(df, transform=get_transforms(augment=True))

    x_eval_1, y1, _ = eval_ds[0]
    x_eval_2, _, _ = eval_ds[0]
    assert x_eval_1.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.allclose(x_eval_1, x_eval_2)
    assert y1 in {0, 1}

    x_tr_1, _, _ = train_ds[0]
    x_tr_2, _, _ = train_ds[0]
    assert x_tr_1.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert not torch.allclose(x_tr_1, x_tr_2)

    # DICOM loading (normal + MONOCHROME1 + all-zero constant array)
    dcm_path = tmp_path / "sample.dcm"
    arr = np.linspace(0, 4000, 128 * 64, dtype=np.uint16).reshape(128, 64)
    _write_test_dicom(dcm_path, arr, monochrome1=True)
    gray_dcm = load_raw_grayscale(dcm_path)
    t_dcm = get_transforms(augment=False)(gray_dcm)
    assert t_dcm.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.isfinite(t_dcm).all()

    zero_dcm = tmp_path / "zero.dcm"
    _write_test_dicom(zero_dcm, np.zeros((64, 64), dtype=np.uint16))
    t_zero = get_transforms(augment=False)(load_raw_grayscale(zero_dcm))
    assert t_zero.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.isfinite(t_zero).all()
