"""Grad-CAM qualitative explainability on held-out folds and single-image inference benchmarking."""

from __future__ import annotations

from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from lymphoscint.data import IMAGE_SIZE, get_transforms, load_raw_grayscale, pad_and_resize_rgb
from lymphoscint.models import ARCH_SPECS, build_model, count_parameters, get_gradcam_target_layer


def compute_gradcam_overlay(
    model: torch.nn.Module,
    model_name: str,
    image_path: str | Path,
    target_class: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rgb_float [0,1], grayscale_cam [0,1], overlay_uint8 [0,255]) for one image."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    gray = load_raw_grayscale(image_path)
    rgb_pil, _ = pad_and_resize_rgb(gray, size=IMAGE_SIZE)
    rgb_float = np.asarray(rgb_pil, dtype=np.float32) / 255.0

    input_tensor = get_transforms(augment=False, image_size=IMAGE_SIZE)(gray).unsqueeze(0).to(device)
    target_layer = get_gradcam_target_layer(model, model_name)

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(int(target_class))],
        )[0]

    overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True, image_weight=0.55)
    return rgb_float, grayscale_cam, overlay


def _pick_quadrant_cases(oof_df: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """Select up to 4 held-out cases covering TP, TN, FP, FN (with graceful fallback if a quadrant is empty)."""
    df = oof_df.copy()
    df["pred"] = (df["prob_raw"] >= 0.5).astype(int)
    used_ids: set[str] = set()
    selected: list[tuple[str, pd.Series]] = []

    specs = [
        ("TP (Doğru Pozitif)", (df["label"] == 1) & (df["pred"] == 1), False),
        ("TN (Doğru Negatif)", (df["label"] == 0) & (df["pred"] == 0), True),
        ("FP (Yanlış Pozitif)", (df["label"] == 0) & (df["pred"] == 1), False),
        ("FN (Yanlış Negatif)", (df["label"] == 1) & (df["pred"] == 0), True),
    ]

    for title, mask, ascending in specs:
        sub = df[mask & (~df["image_id"].isin(used_ids))].sort_values("prob_raw", ascending=ascending)
        if not sub.empty:
            row = sub.iloc[0]
            used_ids.add(str(row["image_id"]))
            selected.append((title, row))

    # Fill any empty error quadrant with borderline cases closest to threshold 0.5
    if len(selected) < 4:
        rem = df[~df["image_id"].isin(used_ids)].copy()
        rem["dist_05"] = (rem["prob_raw"] - 0.5).abs()
        rem = rem.sort_values("dist_05", ascending=True)
        for _, row in rem.iterrows():
            if len(selected) >= 4:
                break
            tag = "Sınır Vaka (Lenfödem)" if int(row["label"]) == 1 else "Sınır Vaka (Sağlam)"
            used_ids.add(str(row["image_id"]))
            selected.append((tag, row))

    return selected


def generate_gradcam_examples(
    meta_df: pd.DataFrame,
    oof_dir: Path,
    ckpt_dir: Path,
    out_gradcam_dir: Path,
    out_fig_path: Path,
    models: list[str] | None = None,
    config_name: str = "both",
    seed: int = 0,
    device: torch.device | None = None,
) -> list[Path]:
    """Generate held-out Grad-CAM overlays per model and a multi-model Turkish summary figure."""
    if models is None:
        models = list(ARCH_SPECS.keys())
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path_map = dict(zip(meta_df["image_id"].astype(str), meta_df["resolved_path"].astype(str)))
    saved_paths: list[Path] = []

    oof_by_model: dict[str, pd.DataFrame] = {}
    for m in models:
        f = oof_dir / f"{m}__{config_name}__seed{seed}.csv"
        if f.exists():
            oof_by_model[m] = pd.read_csv(f)

    if not oof_by_model:
        return saved_paths

    # Pick reference cases from the first available model's OOF predictions
    ref_model = next(iter(oof_by_model.keys()))
    cases = _pick_quadrant_cases(oof_by_model[ref_model])

    # Cache loaded fold models only as needed
    loaded_models: dict[tuple[str, int], torch.nn.Module] = {}

    def _get_fold_model(m_name: str, fold_idx: int) -> torch.nn.Module | None:
        key = (m_name, fold_idx)
        if key in loaded_models:
            return loaded_models[key]
        ckpt_path = ckpt_dir / f"{m_name}__{config_name}__seed{seed}__fold{fold_idx}.pt"
        if not ckpt_path.exists():
            return None
        net = build_model(m_name, pretrained=False).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        net.load_state_dict(state["state_dict"])
        net.eval()
        loaded_models[key] = net
        return net

    n_rows = len(cases)
    n_cols = 1 + len(models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.3 * n_rows), dpi=300, squeeze=False)

    for r_idx, (case_label, ref_row) in enumerate(cases):
        img_id = str(ref_row["image_id"])
        true_y = int(ref_row["label"])
        img_path = path_map[img_id]

        gray = load_raw_grayscale(img_path)
        rgb_pil, _ = pad_and_resize_rgb(gray, size=IMAGE_SIZE)
        ax0 = axes[r_idx, 0]
        ax0.imshow(np.asarray(rgb_pil))
        true_tr = "Lenfödem (1)" if true_y == 1 else "Sağlam (0)"
        ax0.set_title(f"{case_label}\n{img_id} | Gerçek: {true_tr}", fontsize=8.5, fontweight="bold")
        ax0.axis("off")

        for c_idx, m_name in enumerate(models, start=1):
            ax = axes[r_idx, c_idx]
            mdf = oof_by_model.get(m_name)
            if mdf is None:
                ax.axis("off")
                continue
            mrow = mdf[mdf["image_id"].astype(str) == img_id]
            if mrow.empty:
                ax.axis("off")
                continue
            fold_idx = int(mrow["fold"].iloc[0])
            prob = float(mrow["prob_raw"].iloc[0])
            pred_cls = int(prob >= 0.5)

            net = _get_fold_model(m_name, fold_idx)
            if net is None:
                ax.axis("off")
                continue

            # Explain the predicted class so errors show what drove the wrong decision
            _, _, overlay = compute_gradcam_overlay(
                net, m_name, img_path, target_class=pred_cls, device=device
            )
            model_dir = out_gradcam_dir / m_name
            model_dir.mkdir(parents=True, exist_ok=True)
            indiv_path = model_dir / f"{img_id}_pred{pred_cls}_prob{prob:.2f}.png"
            plt.imsave(indiv_path, overlay)
            saved_paths.append(indiv_path)

            disp = ARCH_SPECS[m_name]["display_name"]
            pred_tr = "Lenfödem" if pred_cls == 1 else "Sağlam"
            ax.imshow(overlay)
            ax.set_title(f"{disp}\nTahmin: {pred_tr} (p={prob:.2f})", fontsize=8.5)
            ax.axis("off")

    fig.suptitle(
        f"Grad-CAM Açıklanabilirlik Analizi ({config_name}, Tohum {seed} — Test Katmanı Çıktıları)",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(out_fig_path)
    return saved_paths


def benchmark_inference(
    models: list[str] | None = None,
    warmup: int = 20,
    runs: int = 100,
    image_size: int = IMAGE_SIZE,
) -> pd.DataFrame:
    """Measure single-image inference latency (ms/image) on GPU (if available) and CPU, plus parameter count."""
    if models is None:
        models = list(ARCH_SPECS.keys())

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")

    rows = []
    for m_name in models:
        net_cpu = build_model(m_name, pretrained=False)
        n_params = count_parameters(net_cpu)
        size_mb = sum(p.numel() * p.element_size() for p in net_cpu.parameters()) / (1024.0 * 1024.0)
        entry: dict[str, str | float] = {
            "model": m_name,
            "display_name": ARCH_SPECS[m_name]["display_name"],
            "params_m": n_params / 1e6,
            "size_mb": size_mb,
        }

        for dev_name in devices:
            dev = torch.device(dev_name)
            net = build_model(m_name, pretrained=False).to(dev).eval()
            x = torch.randn(1, 3, image_size, image_size, device=dev)

            with torch.inference_mode():
                for _ in range(warmup):
                    _ = net(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()

                timings_ms = []
                for _ in range(runs):
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _ = net(x)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    timings_ms.append((t1 - t0) * 1000.0)

            arr = np.asarray(timings_ms, dtype=np.float64)
            entry[f"{dev_name}_ms_mean"] = float(np.mean(arr))
            entry[f"{dev_name}_ms_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

        rows.append(entry)

    return pd.DataFrame(rows)
