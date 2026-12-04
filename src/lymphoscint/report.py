"""Aggregate out-of-fold CSVs into thesis tables (CSV + Markdown) and 300-DPI Turkish figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from lymphoscint.models import ARCH_SPECS
from lymphoscint.train import CONFIG_SPECS
from lymphoscint.metrics import (
    bootstrap_ci,
    brier_score,
    classification_metrics,
    cross_fit_temperature,
    ece,
    majority_baseline_metrics,
    paired_bootstrap_delta,
    reliability_bins,
)


def _fast_specificity(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    neg = y == 0
    denom = int(neg.sum())
    return float(((p[neg] < thr).sum()) / denom) if denom else 0.0


def _fast_recall(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    pos = y == 1
    denom = int(pos.sum())
    return float(((p[pos] >= thr).sum()) / denom) if denom else 0.0


def _fast_f1(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom else 0.0


def _fast_balanced_accuracy(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    return 0.5 * (_fast_recall(y, p, thr) + _fast_specificity(y, p, thr))


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def load_all_oof(oof_dir: Path, calib_mode: str = "crossfit") -> pd.DataFrame:
    """Load all `<model>__<config>__seed<seed>.csv` files and attach calibrated probabilities."""
    files = sorted(oof_dir.glob("*__*__seed*.csv"))
    if not files:
        raise FileNotFoundError(f"No out-of-fold CSV files found in {oof_dir}")

    parts = []
    for f in files:
        df = pd.read_csv(f)
        if calib_mode == "inner" and "prob_cal_inner" in df.columns:
            df["prob_cal"] = df["prob_cal_inner"]
            df["temperature"] = df["temperature_inner"]
        else:
            df = cross_fit_temperature(df)
            df["prob_cal"] = df["prob_cal_crossfit"]
            df["temperature"] = df["temperature_crossfit"]
        parts.append(df)

    return pd.concat(parts, ignore_index=True)


def build_classification_table(
    all_oof: pd.DataFrame,
    n_boot: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Ç2 classification summary (numeric CSV + formatted Turkish Markdown table)."""
    first_group = next(iter(all_oof.groupby(["model", "config", "seed"])))[1]
    y_ref = first_group["label"].to_numpy(dtype=np.int64)
    base = majority_baseline_metrics(y_ref)

    num_rows = [{
        "model": "majority_baseline",
        "model_tr": "Temel Model (Hep Lenfödemli)",
        "config": "baseline",
        "config_tr": "Sabit Çoğunluk",
        "n_seeds": 0,
        "accuracy_mean": base["accuracy"],
        "accuracy_sd": 0.0,
        "precision_mean": base["precision"],
        "precision_sd": 0.0,
        "recall_mean": base["recall"],
        "recall_sd": 0.0,
        "specificity_mean": base["specificity"],
        "specificity_sd": 0.0,
        "specificity_ci_low": 0.0,
        "specificity_ci_high": 0.0,
        "f1_mean": base["f1"],
        "f1_sd": 0.0,
        "f1_ci_low": base["f1"],
        "f1_ci_high": base["f1"],
        "roc_auc_mean": base["roc_auc"],
        "roc_auc_sd": 0.0,
        "balanced_accuracy_mean": base["balanced_accuracy"],
        "balanced_accuracy_sd": 0.0,
        "mcc_mean": base["mcc"],
        "mcc_sd": 0.0,
        "tn_mean": float(base["tn"]),
        "fp_mean": float(base["fp"]),
        "fn_mean": float(base["fn"]),
        "tp_mean": float(base["tp"]),
    }]

    model_order = [m for m in ARCH_SPECS if m in set(all_oof["model"])]
    config_order = [c for c in CONFIG_SPECS if c in set(all_oof["config"])]

    spec_fn = _fast_specificity
    f1_fn = _fast_f1

    for m in model_order:
        for c in config_order:
            sub = all_oof[(all_oof["model"] == m) & (all_oof["config"] == c)]
            if sub.empty:
                continue
            per_seed = []
            for _, sdf in sub.groupby("seed"):
                met = classification_metrics(
                    sdf["label"].to_numpy(dtype=np.int64),
                    sdf["prob_raw"].to_numpy(dtype=np.float64),
                )
                per_seed.append(met)
            ps_df = pd.DataFrame(per_seed)
            ddof = 1 if len(ps_df) > 1 else 0

            _, spec_lo, spec_hi = bootstrap_ci(sub, spec_fn, prob_col="prob_raw", n_boot=n_boot)
            _, f1_lo, f1_hi = bootstrap_ci(sub, f1_fn, prob_col="prob_raw", n_boot=n_boot)

            row = {
                "model": m,
                "model_tr": ARCH_SPECS[m]["display_name"],
                "config": c,
                "config_tr": str(CONFIG_SPECS[c]["display_tr"]),
                "n_seeds": len(ps_df),
            }
            for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "balanced_accuracy", "mcc"]:
                row[f"{k}_mean"] = float(ps_df[k].mean())
                row[f"{k}_sd"] = float(ps_df[k].std(ddof=ddof))
            row["specificity_ci_low"] = spec_lo
            row["specificity_ci_high"] = spec_hi
            row["f1_ci_low"] = f1_lo
            row["f1_ci_high"] = f1_hi
            for k in ["tn", "fp", "fn", "tp"]:
                row[f"{k}_mean"] = float(ps_df[k].mean())
            num_rows.append(row)

    num_df = pd.DataFrame(num_rows)

    fmt_rows = []
    for _, r in num_df.iterrows():
        fmt_rows.append({
            "Mimari": r["model_tr"],
            "Konfigürasyon": r["config_tr"],
            "Accuracy (±SS)": f"{r['accuracy_mean']:.3f} ± {r['accuracy_sd']:.3f}",
            "Precision": f"{r['precision_mean']:.3f} ± {r['precision_sd']:.3f}",
            "Recall / Duyarlılık": f"{r['recall_mean']:.3f} ± {r['recall_sd']:.3f}",
            "Specificity / Özgüllük [%95 GA]": (
                f"{r['specificity_mean']:.3f} ± {r['specificity_sd']:.3f} "
                f"[{r['specificity_ci_low']:.3f}, {r['specificity_ci_high']:.3f}]"
            ),
            "F1 [%95 GA]": (
                f"{r['f1_mean']:.3f} ± {r['f1_sd']:.3f} "
                f"[{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}]"
            ),
            "ROC-AUC": f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_sd']:.3f}",
            "Dengeli Doğruluk": f"{r['balanced_accuracy_mean']:.3f} ± {r['balanced_accuracy_sd']:.3f}",
            "MCC": f"{r['mcc_mean']:.3f} ± {r['mcc_sd']:.3f}",
            "Ort. KM (TN/FP/FN/TP)": (
                f"{r['tn_mean']:.1f}/{r['fp_mean']:.1f}/{r['fn_mean']:.1f}/{r['tp_mean']:.1f}"
            ),
        })
    return num_df, pd.DataFrame(fmt_rows)


def build_imbalance_delta_table(
    all_oof: pd.DataFrame,
    n_boot: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Ç3 paired bootstrap Δ table comparing weighted/augmented/both against raw."""
    spec_fn = _fast_specificity
    rec_fn = _fast_recall
    f1_fn = _fast_f1
    bal_fn = _fast_balanced_accuracy

    model_order = [m for m in ARCH_SPECS if m in set(all_oof["model"])]
    treat_configs = [c for c in ["weighted", "augmented", "both"] if c in set(all_oof["config"])]

    num_rows = []
    for m in model_order:
        base_df = all_oof[(all_oof["model"] == m) & (all_oof["config"] == "raw")]
        if base_df.empty:
            continue
        for c in treat_configs:
            treat_df = all_oof[(all_oof["model"] == m) & (all_oof["config"] == c)]
            if treat_df.empty:
                continue
            d_spec, d_spec_lo, d_spec_hi = paired_bootstrap_delta(treat_df, base_df, spec_fn, n_boot=n_boot)
            d_rec, d_rec_lo, d_rec_hi = paired_bootstrap_delta(treat_df, base_df, rec_fn, n_boot=n_boot)
            d_f1, d_f1_lo, d_f1_hi = paired_bootstrap_delta(treat_df, base_df, f1_fn, n_boot=n_boot)
            d_bal, d_bal_lo, d_bal_hi = paired_bootstrap_delta(treat_df, base_df, bal_fn, n_boot=n_boot)

            num_rows.append({
                "model": m,
                "model_tr": ARCH_SPECS[m]["display_name"],
                "config": c,
                "config_tr": str(CONFIG_SPECS[c]["display_tr"]),
                "delta_specificity": d_spec,
                "delta_specificity_ci_low": d_spec_lo,
                "delta_specificity_ci_high": d_spec_hi,
                "delta_recall": d_rec,
                "delta_recall_ci_low": d_rec_lo,
                "delta_recall_ci_high": d_rec_hi,
                "delta_f1": d_f1,
                "delta_f1_ci_low": d_f1_lo,
                "delta_f1_ci_high": d_f1_hi,
                "delta_balanced_acc": d_bal,
                "delta_balanced_acc_ci_low": d_bal_lo,
                "delta_balanced_acc_ci_high": d_bal_hi,
            })

    num_df = pd.DataFrame(num_rows)
    fmt_rows = []
    for _, r in num_df.iterrows():
        fmt_rows.append({
            "Mimari": r["model_tr"],
            "Karşılaştırılan Konfigürasyon (vs. Ham)": r["config_tr"],
            "Δ Specificity [%95 GA]": (
                f"{r['delta_specificity']:+.3f} [{r['delta_specificity_ci_low']:+.3f}, {r['delta_specificity_ci_high']:+.3f}]"
            ),
            "Δ Recall [%95 GA]": (
                f"{r['delta_recall']:+.3f} [{r['delta_recall_ci_low']:+.3f}, {r['delta_recall_ci_high']:+.3f}]"
            ),
            "Δ F1 [%95 GA]": (
                f"{r['delta_f1']:+.3f} [{r['delta_f1_ci_low']:+.3f}, {r['delta_f1_ci_high']:+.3f}]"
            ),
            "Δ Dengeli Doğruluk [%95 GA]": (
                f"{r['delta_balanced_acc']:+.3f} [{r['delta_balanced_acc_ci_low']:+.3f}, {r['delta_balanced_acc_ci_high']:+.3f}]"
            ),
        })
    return num_df, pd.DataFrame(fmt_rows)


def build_calibration_table(
    all_oof: pd.DataFrame,
    n_bins: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Ç4 calibration summary (ECE & Brier before/after Temperature Scaling across models & configs)."""
    model_order = [m for m in ARCH_SPECS if m in set(all_oof["model"])]
    config_order = [c for c in CONFIG_SPECS if c in set(all_oof["config"])]

    num_rows = []
    for m in model_order:
        for c in config_order:
            sub = all_oof[(all_oof["model"] == m) & (all_oof["config"] == c)]
            if sub.empty:
                continue
            seed_stats = []
            for _, sdf in sub.groupby("seed"):
                y = sdf["label"].to_numpy(dtype=np.int64)
                p_raw = sdf["prob_raw"].to_numpy(dtype=np.float64)
                p_cal = sdf["prob_cal"].to_numpy(dtype=np.float64)
                t_mean = float(sdf["temperature"].mean())
                seed_stats.append({
                    "ece_before": ece(y, p_raw, n_bins=n_bins),
                    "ece_after": ece(y, p_cal, n_bins=n_bins),
                    "brier_before": brier_score(y, p_raw),
                    "brier_after": brier_score(y, p_cal),
                    "temp": t_mean,
                })
            st = pd.DataFrame(seed_stats)
            ddof = 1 if len(st) > 1 else 0
            eb = float(st["ece_before"].mean())
            ea = float(st["ece_after"].mean())
            num_rows.append({
                "model": m,
                "model_tr": ARCH_SPECS[m]["display_name"],
                "config": c,
                "config_tr": str(CONFIG_SPECS[c]["display_tr"]),
                "ece_before_mean": eb,
                "ece_before_sd": float(st["ece_before"].std(ddof=ddof)),
                "ece_after_mean": ea,
                "ece_after_sd": float(st["ece_after"].std(ddof=ddof)),
                "delta_ece": ea - eb,
                "ece_improved": bool(ea < eb),
                "brier_before_mean": float(st["brier_before"].mean()),
                "brier_before_sd": float(st["brier_before"].std(ddof=ddof)),
                "brier_after_mean": float(st["brier_after"].mean()),
                "brier_after_sd": float(st["brier_after"].std(ddof=ddof)),
                "temperature_mean": float(st["temp"].mean()),
                "temperature_sd": float(st["temp"].std(ddof=ddof)),
            })

    num_df = pd.DataFrame(num_rows)
    fmt_rows = []
    for _, r in num_df.iterrows():
        fmt_rows.append({
            "Mimari": r["model_tr"],
            "Konfigürasyon": r["config_tr"],
            "ECE Öncesi (±SS)": f"{r['ece_before_mean']:.4f} ± {r['ece_before_sd']:.4f}",
            "ECE Sonrası (±SS)": f"{r['ece_after_mean']:.4f} ± {r['ece_after_sd']:.4f}",
            "Δ ECE": f"{r['delta_ece']:+.4f}",
            "Brier Öncesi (±SS)": f"{r['brier_before_mean']:.4f} ± {r['brier_before_sd']:.4f}",
            "Brier Sonrası (±SS)": f"{r['brier_after_mean']:.4f} ± {r['brier_after_sd']:.4f}",
            "Sıcaklık T (±SS)": f"{r['temperature_mean']:.2f} ± {r['temperature_sd']:.2f}",
            "ECE Düştü mü?": "Evet" if r["ece_improved"] else "Hayır",
        })
    return num_df, pd.DataFrame(fmt_rows)


def format_efficiency_table(eff_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    has_cuda = "cuda_ms_mean" in eff_df.columns
    for _, r in eff_df.iterrows():
        entry = {
            "Mimari": r["display_name"],
            "Parametre Sayısı (M)": f"{r['params_m']:.2f}",
            "Model Boyutu (MB)": f"{r['size_mb']:.1f}",
        }
        if has_cuda:
            entry["GPU Çıkarım Süresi (ms/görüntü)"] = f"{r['cuda_ms_mean']:.2f} ± {r['cuda_ms_std']:.2f}"
        entry["CPU Çıkarım Süresi (ms/görüntü)"] = f"{r['cpu_ms_mean']:.2f} ± {r['cpu_ms_std']:.2f}"
        rows.append(entry)
    return pd.DataFrame(rows)


def plot_confusion_matrices(all_oof: pd.DataFrame, out_path: Path) -> None:
    """Plot seed-averaged confusion matrices comparing 'raw' vs 'both' across all models."""
    models = [m for m in ARCH_SPECS if m in set(all_oof["model"])]
    configs = [c for c in ["raw", "both"] if c in set(all_oof["config"])]
    if not models or not configs:
        return

    fig, axes = plt.subplots(
        len(configs),
        len(models),
        figsize=(4.2 * len(models), 3.7 * len(configs)),
        dpi=300,
        squeeze=False,
    )

    for r_idx, cfg in enumerate(configs):
        for c_idx, m in enumerate(models):
            ax = axes[r_idx, c_idx]
            sub = all_oof[(all_oof["model"] == m) & (all_oof["config"] == cfg)]
            if sub.empty:
                ax.axis("off")
                continue
            mats = []
            for _, sdf in sub.groupby("seed"):
                cm = classification_metrics(sdf["label"].to_numpy(), sdf["prob_raw"].to_numpy())["confusion_matrix"]
                mats.append(np.asarray(cm, dtype=np.float64))
            mean_cm = np.mean(mats, axis=0)
            annot = np.array([[f"{mean_cm[i, j]:.1f}" for j in range(2)] for i in range(2)])
            sns.heatmap(
                mean_cm,
                annot=annot,
                fmt="",
                cmap="Blues",
                cbar=False,
                xticklabels=["Sağlam (0)", "Lenfödem (1)"],
                yticklabels=["Sağlam (0)", "Lenfödem (1)"],
                ax=ax,
                annot_kws={"size": 11, "weight": "bold"},
            )
            ax.set_title(f"{ARCH_SPECS[m]['display_name']} — {CONFIG_SPECS[cfg]['display_tr']}", fontsize=10, fontweight="bold")
            ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=9)
            ax.set_ylabel("Gerçek Sınıf", fontsize=9)

    fig.suptitle("Ortalama Karışıklık Matrisleri (Tohumlar Üzerinden Ortalama, N=60)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(all_oof: pd.DataFrame, out_path: Path, config_name: str = "both") -> None:
    """Plot mean ROC curves (±1 SD across seeds) for each architecture."""
    models = [m for m in ARCH_SPECS if m in set(all_oof["model"])]
    cfg_to_use = config_name if config_name in set(all_oof["config"]) else str(all_oof["config"].iloc[0])

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    grid_fpr = np.linspace(0.0, 1.0, 101)
    palette = ["#1f77b4", "#d62728", "#2ca02c"]

    for idx, m in enumerate(models):
        sub = all_oof[(all_oof["model"] == m) & (all_oof["config"] == cfg_to_use)]
        if sub.empty:
            continue
        tprs = []
        aucs = []
        for _, sdf in sub.groupby("seed"):
            y = sdf["label"].to_numpy(dtype=np.int64)
            p = sdf["prob_raw"].to_numpy(dtype=np.float64)
            fpr, tpr, _ = roc_curve(y, p)
            interp_tpr = np.interp(grid_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(float(classification_metrics(y, p)["roc_auc"]))
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0, ddof=1 if len(tprs) > 1 else 0)
        color = palette[idx % len(palette)]
        label = f"{ARCH_SPECS[m]['display_name']} (AUC = {np.mean(aucs):.3f} ± {np.std(aucs, ddof=1 if len(aucs)>1 else 0):.3f})"
        ax.plot(grid_fpr, mean_tpr, color=color, lw=2.2, label=label)
        ax.fill_between(
            grid_fpr,
            np.clip(mean_tpr - std_tpr, 0.0, 1.0),
            np.clip(mean_tpr + std_tpr, 0.0, 1.0),
            color=color,
            alpha=0.15,
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Rastgele / Çoğunluk Temel Modeli (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("Yanlış Pozitif Oranı (1 − Specificity)", fontsize=10)
    ax.set_ylabel("Doğru Pozitif Oranı (Recall / Duyarlılık)", fontsize=10)
    ax.set_title(f"ROC Eğrileri Karşılaştırması ({CONFIG_SPECS[cfg_to_use]['display_tr']})", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_imbalance_forest(delta_df: pd.DataFrame, out_path: Path) -> None:
    """Plot forest chart of paired bootstrap Δ Specificity, Δ Recall, and Δ F1 relative to raw."""
    if delta_df.empty:
        return

    metrics_info = [
        ("delta_specificity", "Δ Specificity (Özgüllük)"),
        ("delta_recall", "Δ Recall (Duyarlılık)"),
        ("delta_f1", "Δ F1 Skoru"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=300, sharey=True)
    y_labels = [f"{r['model_tr']} | {r['config_tr']}" for _, r in delta_df.iterrows()]
    y_pos = np.arange(len(delta_df))

    for ax, (col, title) in zip(axes, metrics_info):
        pts = delta_df[col].to_numpy()
        lo = delta_df[f"{col}_ci_low"].to_numpy()
        hi = delta_df[f"{col}_ci_high"].to_numpy()
        err_low = np.maximum(pts - lo, 0.0)
        err_high = np.maximum(hi - pts, 0.0)

        ax.axvline(0.0, color="crimson", linestyle="--", lw=1.2, alpha=0.8)
        ax.errorbar(
            pts,
            y_pos,
            xerr=[err_low, err_high],
            fmt="o",
            color="#1f4e79",
            ecolor="#4b8bbe",
            elinewidth=2.0,
            capsize=4,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Ham Modele Göre Değişim (%95 Bootstrap GA)", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Sınıf Dengesizliği Müdahalelerinin Sağlamlık Üzerindeki Etkisi (Ç3)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagrams(
    all_oof: pd.DataFrame,
    out_path: Path,
    config_name: str = "raw",
    n_bins: int = 5,
) -> None:
    """Plot 5-bin reliability diagrams before and after Temperature Scaling across architectures."""
    models = [m for m in ARCH_SPECS if m in set(all_oof["model"])]
    if not models:
        return
    cfg_to_use = config_name if config_name in set(all_oof["config"]) else str(all_oof["config"].iloc[0])

    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.3), dpi=300, sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, m in zip(axes, models):
        sub = all_oof[(all_oof["model"] == m) & (all_oof["config"] == cfg_to_use)]
        if sub.empty:
            ax.axis("off")
            continue
        y = sub["label"].to_numpy(dtype=np.int64)
        p_raw = sub["prob_raw"].to_numpy(dtype=np.float64)
        p_cal = sub["prob_cal"].to_numpy(dtype=np.float64)

        bins_raw = reliability_bins(y, p_raw, n_bins=n_bins).dropna(subset=["mean_pred"])
        bins_cal = reliability_bins(y, p_cal, n_bins=n_bins).dropna(subset=["mean_pred"])

        ece_b = ece(y, p_raw, n_bins=n_bins)
        ece_a = ece(y, p_cal, n_bins=n_bins)

        ax.plot([0.5, 1.0], [0.5, 1.0], "k--", lw=1.2, label="Mükemmel Kalibrasyon")
        ax.plot(
            bins_raw["mean_pred"],
            bins_raw["emp_rate"],
            "s-",
            color="#d62728",
            lw=2.0,
            markersize=6,
            label=f"Öncesi (ECE={ece_b:.3f})",
        )
        ax.plot(
            bins_cal["mean_pred"],
            bins_cal["emp_rate"],
            "o-",
            color="#2ca02c",
            lw=2.0,
            markersize=6,
            label=f"Temp. Scaling (ECE={ece_a:.3f})",
        )
        ax.set_xlim([0.48, 1.02])
        ax.set_ylim([0.0, 1.02])
        ax.set_title(f"{ARCH_SPECS[m]['display_name']} ({CONFIG_SPECS[cfg_to_use]['display_tr']})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Ortalama Tahmin Güveni (Confidence)", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    axes[0].set_ylabel("Gözlenen Doğruluk (Accuracy)", fontsize=9.5)
    fig.suptitle(f"Güvenilirlik Diyagramları — Kalibrasyon Öncesi ve Sonrası ({n_bins} Kutu)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_all_reports(
    all_oof: pd.DataFrame,
    eff_df: pd.DataFrame,
    results_dir: Path,
    n_boot: int = 2000,
) -> dict[str, Path]:
    """Generate all CSV/Markdown tables, figures, and consolidated Turkish report."""
    tables_dir = results_dir / "tables"
    figs_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    cls_num, cls_fmt = build_classification_table(all_oof, n_boot=n_boot)
    delta_num, delta_fmt = build_imbalance_delta_table(all_oof, n_boot=n_boot)
    cal_num, cal_fmt = build_calibration_table(all_oof, n_bins=5)
    eff_fmt = format_efficiency_table(eff_df)

    outputs: dict[str, Path] = {}

    for stem, num_d, fmt_d in [
        ("table_classification", cls_num, cls_fmt),
        ("table_imbalance_delta", delta_num, delta_fmt),
        ("table_calibration", cal_num, cal_fmt),
        ("table_efficiency", eff_df, eff_fmt),
    ]:
        csv_p = tables_dir / f"{stem}.csv"
        md_p = tables_dir / f"{stem}.md"
        num_d.to_csv(csv_p, index=False)
        md_p.write_text(_df_to_markdown(fmt_d), encoding="utf-8")
        outputs[f"{stem}_csv"] = csv_p
        outputs[f"{stem}_md"] = md_p

    cm_fig = figs_dir / "fig_confusion_matrices.png"
    roc_fig = figs_dir / "fig_roc_curves.png"
    forest_fig = figs_dir / "fig_imbalance_deltas.png"
    rel_raw_fig = figs_dir / "fig_reliability_diagrams_raw.png"
    rel_both_fig = figs_dir / "fig_reliability_diagrams_both.png"

    plot_confusion_matrices(all_oof, cm_fig)
    plot_roc_curves(all_oof, roc_fig, config_name="both")
    plot_imbalance_forest(delta_num, forest_fig)
    plot_reliability_diagrams(all_oof, rel_raw_fig, config_name="raw", n_bins=5)
    if "both" in set(all_oof["config"]):
        plot_reliability_diagrams(all_oof, rel_both_fig, config_name="both", n_bins=5)

    outputs["fig_cm"] = cm_fig
    outputs["fig_roc"] = roc_fig
    outputs["fig_forest"] = forest_fig
    outputs["fig_reliability_raw"] = rel_raw_fig

    # Count in how many architectures ECE improved under raw & overall
    raw_cal = cal_num[cal_num["config"] == "raw"]
    n_improved_raw = int(raw_cal["ece_improved"].sum()) if not raw_cal.empty else 0
    n_models_improved_any = int(cal_num.groupby("model")["ece_improved"].any().sum()) if not cal_num.empty else 0

    summary_md = results_dir / "summary_report_tr.md"
    summary_text = f"""# Lenfosintigrafi Veri Setinde Derin Öğrenme Deney Sonuçları Raporu

## 1. Genel Bakış ve Veri Seti Özeti
- **Toplam Görüntü Sayısı:** 60 gerçek lenfosintigrafi görüntüsü (50 lenfödemli hasta [%83,3], 10 sağlam kontrol [%16,7]).
- **Doğrulama Protokolü:** Hasta bazlı sızıntı önlemeli (`StratifiedGroupKFold`) 5-katlı katmanlı çapraz doğrulama (her katmanda ~48 eğitim, ~12 test) × {int(all_oof['seed'].nunique())} farklı rastgele tohum.
- **Temel Karşılaştırma Noktası:** Tüm örneklere "lenfödemli" tahmini yapan çoğunluk sınıfı modeli **%83,3 Accuracy** elde etmesine karşın **%0,0 Specificity (Özgüllük)** üretmektedir.

## 2. Ç2 — Temel Sınıflandırma ve Mimari Karşılaştırması
{_df_to_markdown(cls_fmt)}

## 3. Ç3 — Sınıf Dengesizliği ve Sağlamlık Analizi (Eşleştirilmiş Bootstrap %95 Güven Aralıkları)
{_df_to_markdown(delta_fmt)}

## 4. Ç4 — Olasılık Kalibrasyonu (Temperature Scaling, 5 Kutu ECE ve Brier Skoru)
- Ham konfigürasyonda Temperature Scaling sonrası ECE düşen model sayısı: **{n_improved_raw} / {len(raw_cal)}** (tüm konfigürasyonlar genelinde en az bir konfigürasyonda ECE düşen mimari sayısı: **{n_models_improved_any}**).

{_df_to_markdown(cal_fmt)}

## 5. Ç4 — Hesaplama Verimliliği ve Çıkarım Süresi (Batch=1, 224×224)
{_df_to_markdown(eff_fmt)}

## 6. Sınırlılıklar ve Etik Notlar
- Azınlık sınıfının yalnızca 10 sağlam görüntüden oluşması sebebiyle tekil katman metrikleri yerine birleştirilmiş katman dışı (out-of-fold) tahminler ve 2000 tekrarlı küme-duyarlı bootstrap %95 güven aralıkları kullanılmıştır.
- ECE hesabı küçük örneklem kısıtı nedeniyle 5 eşit genişlikli kutu (bin) üzerinden gerçekleştirilmiştir.
- Grad-CAM ısı haritaları lezyon/tutulum maskesi bulunmadığından niteliksel karar destek incelemesi amaçlıdır; sistem tıbbi tanı cihazı değildir.
"""
    summary_md.write_text(summary_text, encoding="utf-8")
    outputs["summary_md"] = summary_md
    return outputs
