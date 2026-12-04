"""Run the 3 models × 4 configs × K seeds × 5 folds lymphoscintigraphy experiment grid."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import pandas as pd
import torch

from lymphoscint.data import load_metadata, make_folds
from lymphoscint.models import list_architectures
from lymphoscint.train import CONFIG_SPECS, DEFAULT_SCHEDULE, FAST_SCHEDULE, TrainSchedule, train_fold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate lymphoscintigraphy models via 5-fold stratified group CV.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", default=["all"], help="'all' or subset of resnet50 densenet121 efficientnet_b0")
    parser.add_argument("--configs", nargs="+", default=["all"], help="'all' or subset of raw weighted augmented both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--calib", choices=["crossfit", "inner"], default="crossfit")
    parser.add_argument("--fast", action="store_true", help="1 epoch per phase smoke test")
    parser.add_argument("--allow-hflip", action="store_true", help="Allow horizontal flip in controlled augmentation")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights (offline unit tests only)")
    parser.add_argument("--checkpoint-seed", type=int, default=0, help="Seed for which fold checkpoints are saved for Grad-CAM")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if OOF CSV already exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_metadata(args.metadata)

    all_models = list_architectures()
    models = all_models if "all" in args.models else args.models
    for m in models:
        if m not in all_models:
            raise ValueError(f"Unsupported model {m!r}. Valid: {all_models}")

    all_configs = list(CONFIG_SPECS.keys())
    configs = all_configs if "all" in args.configs else args.configs
    for c in configs:
        if c not in all_configs:
            raise ValueError(f"Unsupported config {c!r}. Valid: {all_configs}")

    base_sched = FAST_SCHEDULE if args.fast else DEFAULT_SCHEDULE
    schedule = TrainSchedule(
        head_epochs=base_sched.head_epochs,
        finetune_epochs=base_sched.finetune_epochs,
        head_lr=base_sched.head_lr,
        finetune_lr=base_sched.finetune_lr,
        weight_decay=base_sched.weight_decay,
        batch_size=base_sched.batch_size,
        allow_hflip=args.allow_hflip,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_dir = args.results_dir / "oof"
    ckpt_dir = args.results_dir / "checkpoints"
    oof_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compute exact identical folds per seed so all models & configs share identical splits
    folds_by_seed = {s: make_folds(df, n_splits=args.n_splits, seed=s) for s in args.seeds}

    total_combos = len(models) * len(configs) * len(args.seeds)
    done_combos = 0
    t_global = time.perf_counter()

    print(
        f"Dataset: {len(df)} images ({int((df['label']==1).sum())} lymphedema, {int((df['label']==0).sum())} healthy, "
        f"{df['patient_id'].nunique()} patient groups) | Device: {device} | Calib: {args.calib}"
    )

    for m in models:
        for c in configs:
            for s in args.seeds:
                done_combos += 1
                oof_file = oof_dir / f"{m}__{c}__seed{s}.csv"
                if oof_file.exists() and not args.overwrite:
                    print(f"[{done_combos}/{total_combos}] SKIP existing {oof_file.name}")
                    continue

                t0 = time.perf_counter()
                fold_dfs = []
                for fold_idx, (train_df, test_df) in enumerate(folds_by_seed[s]):
                    save_ckpt = None
                    if s == args.checkpoint_seed and c in {"both", "raw"}:
                        save_ckpt = ckpt_dir / f"{m}__{c}__seed{s}__fold{fold_idx}.pt"

                    fold_out = train_fold(
                        model_name=m,
                        config_name=c,
                        train_df=train_df,
                        test_df=test_df,
                        fold_idx=fold_idx,
                        seed=s,
                        schedule=schedule,
                        calib_mode=args.calib,
                        pretrained=(not args.no_pretrained),
                        device=device,
                        save_checkpoint=save_ckpt,
                    )
                    fold_dfs.append(fold_out)

                oof_df = pd.concat(fold_dfs, ignore_index=True)
                oof_df.to_csv(oof_file, index=False)
                dt = time.perf_counter() - t0
                acc = float(((oof_df["prob_raw"] >= 0.5).astype(int) == oof_df["label"]).mean())
                neg_mask = oof_df["label"] == 0
                spec = float(((oof_df.loc[neg_mask, "prob_raw"] < 0.5).mean())) if neg_mask.any() else 0.0
                print(
                    f"[{done_combos}/{total_combos}] DONE {oof_file.name} in {dt:.1f}s "
                    f"| OOF Acc={acc:.3f}, Spec={spec:.3f}"
                )

    print(f"All runs finished in {(time.perf_counter() - t_global):.1f}s.")


if __name__ == "__main__":
    main()
