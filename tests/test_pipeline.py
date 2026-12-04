"""End-to-end smoke tests for all 3 architectures, Grad-CAM layers, training, and report generation."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import torch

from lymphoscint.explain import compute_gradcam_overlay
from lymphoscint.models import build_model, list_architectures, set_trainable_phase
from scripts.make_synthetic_data import generate_synthetic_dataset


def test_all_architectures_phases_and_gradcam(tmp_path: Path) -> None:
    meta = generate_synthetic_dataset(tmp_path, n_pos=5, n_neg=2, seed=42)
    sample_img = tmp_path / "images" / "SYN_001.png"
    assert meta.exists() and sample_img.exists()

    device = torch.device("cpu")
    for arch in list_architectures():
        model = build_model(arch, pretrained=False).to(device)
        set_trainable_phase(model, arch, "head")
        head_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        set_trainable_phase(model, arch, "last_block")
        block_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert head_trainable > 0
        assert block_trainable > head_trainable

        _, cam, overlay = compute_gradcam_overlay(model, arch, sample_img, target_class=1, device=device)
        assert cam.shape == (224, 224)
        assert overlay.shape == (224, 224, 3)


def test_end_to_end_fast_pipeline_and_reports(tmp_path: Path) -> None:
    data_dir = tmp_path / "syn_data"
    res_dir = tmp_path / "syn_results"
    meta_path = generate_synthetic_dataset(data_dir, n_pos=50, n_neg=10, seed=77)

    cmd_train = [
        sys.executable,
        "scripts/run_experiments.py",
        "--metadata",
        str(meta_path),
        "--results-dir",
        str(res_dir),
        "--models",
        "efficientnet_b0",
        "--configs",
        "raw",
        "both",
        "--seeds",
        "0",
        "--fast",
        "--no-pretrained",
    ]
    subprocess.run(cmd_train, check=True)

    assert (res_dir / "oof" / "efficientnet_b0__raw__seed0.csv").exists()
    assert (res_dir / "oof" / "efficientnet_b0__both__seed0.csv").exists()

    cmd_rep = [
        sys.executable,
        "scripts/make_report.py",
        "--metadata",
        str(meta_path),
        "--results-dir",
        str(res_dir),
        "--n-boot",
        "100",
        "--timing-warmup",
        "2",
        "--timing-runs",
        "5",
    ]
    subprocess.run(cmd_rep, check=True)

    assert (res_dir / "tables" / "table_classification.csv").exists()
    assert (res_dir / "tables" / "table_classification.md").exists()
    assert (res_dir / "tables" / "table_imbalance_delta.csv").exists()
    assert (res_dir / "tables" / "table_calibration.csv").exists()
    assert (res_dir / "tables" / "table_efficiency.csv").exists()
    assert (res_dir / "figures" / "fig_confusion_matrices.png").exists()
    assert (res_dir / "figures" / "fig_roc_curves.png").exists()
    assert (res_dir / "figures" / "fig_imbalance_deltas.png").exists()
    assert (res_dir / "figures" / "fig_reliability_diagrams_raw.png").exists()
    assert (res_dir / "figures" / "fig_gradcam_grid.png").exists()
    assert (res_dir / "summary_report_tr.md").exists()
