"""Generate a synthetic 60-image (50 lymphedema + 10 healthy) scintigraphy-like dataset for testing ONLY."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def _make_limb_scintigram(rng: np.random.Generator, is_lymphedema: bool, height: int = 320, width: int = 160) -> Image.Image:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    canvas = np.zeros((height, width), dtype=np.float32)

    # Injection hotspots at both feet (bottom)
    for cx in (width * 0.34, width * 0.66):
        cy = height * 0.90
        canvas += 90.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 6.5 ** 2))

    # Linear lymphatic tracts up both legs + symmetric inguinal nodes at top
    asym_side = rng.choice([0, 1])
    for side_idx, cx in enumerate((width * 0.36, width * 0.64)):
        blocked = is_lymphedema and (side_idx == asym_side)
        tract_gain = float(rng.uniform(4.0, 11.0)) if blocked else float(rng.uniform(18.0, 28.0))
        mask_y = (yy > height * 0.22) & (yy < height * 0.88)
        tract = tract_gain * np.exp(-((xx - cx) ** 2) / (2.0 * 2.5 ** 2)) * mask_y
        canvas += tract

        # Inguinal lymph nodes
        node_gain = float(rng.uniform(3.0, 14.0)) if blocked else float(rng.uniform(45.0, 70.0))
        cy_node = height * 0.20
        canvas += node_gain * np.exp(-((xx - cx) ** 2 + (yy - cy_node) ** 2) / (2.0 * 5.5 ** 2))

        if blocked:
            # Diffuse dermal backflow cloud along calf/thigh
            bf_y = float(rng.uniform(height * 0.45, height * 0.72))
            bf_amp = float(rng.uniform(22.0, 48.0))
            canvas += bf_amp * np.exp(
                -((xx - cx) ** 2 / (2.0 * 13.0 ** 2) + (yy - bf_y) ** 2 / (2.0 * 32.0 ** 2))
            )

    # Gamma-camera Poisson counting noise + background scatter
    lam = np.clip(canvas + 2.5, 0.1, None)
    noisy = rng.poisson(lam).astype(np.float32)
    hi = max(float(np.percentile(noisy, 99.5)), 1.0)
    img_u8 = np.clip(noisy / hi * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(img_u8, mode="L")


def generate_synthetic_dataset(out_dir: Path, n_pos: int = 50, n_neg: int = 10, seed: int = 123) -> Path:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows = []
    labels = [1] * n_pos + [0] * n_neg
    for i, lbl in enumerate(labels, start=1):
        img_id = f"SYN_{i:03d}"
        rel_file = f"images/{img_id}.png"
        pil_img = _make_limb_scintigram(rng, is_lymphedema=(lbl == 1))
        pil_img.save(out_dir / rel_file)
        rows.append({
            "image_id": img_id,
            "file": rel_file,
            "label": lbl,
            "patient_id": f"PAT_SYN_{i:03d}",
            "source": "synthetic_test_only",
        })

    meta_path = out_dir / "metadata.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic lymphoscintigraphy data for pipeline tests.")
    parser.add_argument("--out-dir", type=Path, default=Path("data_synthetic"), help="Target directory (default: data_synthetic)")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    meta = generate_synthetic_dataset(args.out_dir, seed=args.seed)
    print(f"Generated 60 synthetic test images and {meta}")


if __name__ == "__main__":
    main()
