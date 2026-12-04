"""Build all thesis tables, 300-DPI Turkish figures, Grad-CAM visualizations, and inference timings."""

from __future__ import annotations

import argparse
from pathlib import Path

from lymphoscint.data import load_metadata
from lymphoscint.explain import benchmark_inference, generate_gradcam_examples
from lymphoscint.models import ARCH_SPECS
from lymphoscint.report import load_all_oof, write_all_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate thesis deliverables (Ç2, Ç3, Ç4) from OOF predictions.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--calib", choices=["crossfit", "inner"], default="crossfit")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--gradcam-config", type=str, default="both")
    parser.add_argument("--gradcam-seed", type=int, default=0)
    parser.add_argument("--timing-warmup", type=int, default=20)
    parser.add_argument("--timing-runs", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta_df = load_metadata(args.metadata)
    oof_dir = args.results_dir / "oof"
    ckpt_dir = args.results_dir / "checkpoints"

    all_oof = load_all_oof(oof_dir, calib_mode=args.calib)
    models_present = [m for m in ARCH_SPECS if m in set(all_oof["model"])]

    print("Measuring inference latency (ms/image)...")
    eff_df = benchmark_inference(
        models=models_present,
        warmup=args.timing_warmup,
        runs=args.timing_runs,
    )

    print("Computing metrics, bootstrap confidence intervals, calibration tables, and figures...")
    outputs = write_all_reports(
        all_oof=all_oof,
        eff_df=eff_df,
        results_dir=args.results_dir,
        n_boot=args.n_boot,
    )

    cfg_cam = args.gradcam_config
    if cfg_cam not in set(all_oof["config"]):
        cfg_cam = str(all_oof["config"].iloc[0])

    print(f"Generating Grad-CAM held-out overlays (config={cfg_cam}, seed={args.gradcam_seed})...")
    cam_paths = generate_gradcam_examples(
        meta_df=meta_df,
        oof_dir=oof_dir,
        ckpt_dir=ckpt_dir,
        out_gradcam_dir=args.results_dir / "gradcam",
        out_fig_path=args.results_dir / "figures" / "fig_gradcam_grid.png",
        models=models_present,
        config_name=cfg_cam,
        seed=args.gradcam_seed,
    )

    print(f"Report generation complete. {len(outputs)} table/figure artifacts + {len(cam_paths)} Grad-CAM files saved to {args.results_dir}")


if __name__ == "__main__":
    main()
