"""Classification metrics, calibration (Temperature Scaling, ECE, Brier), and cluster bootstrap CIs."""

from __future__ import annotations

from typing import Callable
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


def softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute positive-class probability P(y=1 | logits / T) in a numerically stable way."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError(f"Expected logits shape (N, 2), got {z.shape}")
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z[:, 1] / np.sum(exp_z, axis=1)


def nll_from_logits(logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    """Mean cross-entropy (negative log-likelihood) for 2-class logits scaled by temperature."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    y = np.asarray(y_true, dtype=np.int64)
    if len(z) == 0:
        raise ValueError("Empty input to nll_from_logits")
    z_max = np.max(z, axis=1)
    logsumexp = z_max + np.log(np.sum(np.exp(z - z_max[:, None]), axis=1))
    chosen = z[np.arange(len(y)), y]
    return float(np.mean(logsumexp - chosen))


def classification_metrics(
    y_true: np.ndarray | list[int],
    p_pos: np.ndarray | list[float],
    thr: float = 0.5,
) -> dict[str, float | int | list[list[int]]]:
    """Compute binary classification metrics (positive=1 lymphedema, negative=0 healthy)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(p_pos, dtype=np.float64)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and p_pos must be non-empty and have equal length.")

    y_pred = (p >= thr).astype(np.int64)
    tp = int(np.sum((y == 1) & (y_pred == 1)))
    tn = int(np.sum((y == 0) & (y_pred == 0)))
    fp = int(np.sum((y == 0) & (y_pred == 1)))
    fn = int(np.sum((y == 1) & (y_pred == 0)))
    n = len(y)

    acc = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    bal_acc = 0.5 * (recall + specificity)

    denom_sq = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    mcc = ((tp * tn) - (fp * fn)) / np.sqrt(denom_sq) if denom_sq > 0.0 else 0.0

    if len(np.unique(y)) == 2:
        auc = float(roc_auc_score(y, p))
    else:
        auc = float("nan")

    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "roc_auc": float(auc),
        "balanced_accuracy": float(bal_acc),
        "mcc": float(mcc),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def majority_baseline_metrics(y_true: np.ndarray | list[int]) -> dict[str, float | int | list[list[int]]]:
    """Metrics for the naive 'always lymphedema' classifier (83.3% accuracy on 50:10)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.ones(len(y), dtype=np.float64) * float(np.mean(y))
    if np.mean(y) < 0.5:
        p = np.ones(len(y), dtype=np.float64)
    res = classification_metrics(y, p, thr=0.5)
    res["roc_auc"] = 0.5
    return res


def brier_score(y_true: np.ndarray | list[int], p_pos: np.ndarray | list[float]) -> float:
    """Mean squared probability error."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pos, dtype=np.float64)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and p_pos must be non-empty and have equal length.")
    return float(np.mean((p - y) ** 2))


def reliability_bins(
    y_true: np.ndarray | list[int],
    p_pos: np.ndarray | list[float],
    n_bins: int = 5,
    mode: str = "confidence",
) -> pd.DataFrame:
    """Compute equal-width calibration bins.

    mode='confidence' (default, Guo et al., 2017): compares top-label confidence max(p, 1-p) in [0.5, 1.0]
        against empirical accuracy across `n_bins` equal-width confidence bins.
    mode='positive': compares predicted P(y=1) in [0.0, 1.0] against empirical fraction of y=1.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(p_pos, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and p_pos must be non-empty and have equal length.")

    if mode == "positive":
        scores = p
        outcomes = y.astype(np.float64)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif mode == "confidence":
        y_hat = (p >= 0.5).astype(np.int64)
        scores = np.where(p >= 0.5, p, 1.0 - p)
        outcomes = (y_hat == y).astype(np.float64)
        edges = np.linspace(0.5, 1.0, n_bins + 1)
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'confidence' or 'positive'.")

    rows = []
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores > lo) & (scores <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_pred = float(np.mean(scores[mask]))
            emp_rate = float(np.mean(outcomes[mask]))
            gap = abs(emp_rate - mean_pred)
        else:
            mean_pred = float("nan")
            emp_rate = float("nan")
            gap = 0.0
        rows.append({
            "bin": b,
            "bin_low": float(lo),
            "bin_high": float(hi),
            "bin_center": float(0.5 * (lo + hi)),
            "count": cnt,
            "weight": cnt / n,
            "mean_pred": mean_pred,
            "emp_rate": emp_rate,
            "abs_gap": float(gap),
        })
    return pd.DataFrame(rows)


def ece(
    y_true: np.ndarray | list[int],
    p_pos: np.ndarray | list[float],
    n_bins: int = 5,
    mode: str = "confidence",
) -> float:
    """Expected Calibration Error with `n_bins` equal-width bins (Guo et al., 2017 confidence ECE by default)."""
    bins_df = reliability_bins(y_true, p_pos, n_bins=n_bins, mode=mode)
    return float(np.sum(bins_df["weight"] * bins_df["abs_gap"]))


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray | list[int],
    t_min: float = 0.25,
    t_max: float = 10.0,
) -> float:
    """Fit scalar Temperature T > 0 minimizing NLL on held-out validation logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(z) == 0 or len(z) != len(y):
        raise ValueError("logits and y_true must be non-empty and match in length.")

    def obj(log_t: float) -> float:
        return nll_from_logits(z, y, temperature=float(np.exp(log_t)))

    res = minimize_scalar(obj, bounds=(np.log(t_min), np.log(t_max)), method="bounded")
    return float(np.clip(np.exp(res.x), t_min, t_max))


def cross_fit_temperature(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Fit fold-wise Temperature T_k on the out-of-fold logits of the OTHER K-1 folds (no test leakage)."""
    df = oof_df.copy().reset_index(drop=True)
    required = {"fold", "label", "logit_0", "logit_1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"oof_df missing required columns: {sorted(missing)}")

    folds = sorted(df["fold"].unique().tolist())
    if len(folds) < 2:
        raise ValueError("cross_fit_temperature requires at least 2 folds.")

    temps = np.zeros(len(df), dtype=np.float64)
    probs_cal = np.zeros(len(df), dtype=np.float64)

    for k in folds:
        val_mask = (df["fold"] != k).to_numpy()
        test_mask = (df["fold"] == k).to_numpy()
        val_logits = df.loc[val_mask, ["logit_0", "logit_1"]].to_numpy(dtype=np.float64)
        val_y = df.loc[val_mask, "label"].to_numpy(dtype=np.int64)
        t_k = fit_temperature(val_logits, val_y)

        test_logits = df.loc[test_mask, ["logit_0", "logit_1"]].to_numpy(dtype=np.float64)
        temps[test_mask] = t_k
        probs_cal[test_mask] = softmax_probs(test_logits, temperature=t_k)

    df["temperature_crossfit"] = temps
    df["prob_cal_crossfit"] = probs_cal
    return df


def _seed_averaged_metric(
    df_by_seed: dict[int, pd.DataFrame],
    cluster_ids: list[str],
    sampled_clusters: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    prob_col: str,
) -> float:
    vals = []
    for _, sdf in df_by_seed.items():
        # Group rows by patient_id for cluster bootstrap
        parts_y = []
        parts_p = []
        grouped = {pid: grp for pid, grp in sdf.groupby("patient_id", sort=False)}
        for pid in sampled_clusters:
            g = grouped[pid]
            parts_y.append(g["label"].to_numpy(dtype=np.int64))
            parts_p.append(g[prob_col].to_numpy(dtype=np.float64))
        y_b = np.concatenate(parts_y)
        p_b = np.concatenate(parts_p)
        vals.append(metric_fn(y_b, p_b))
    return float(np.mean(vals))


def bootstrap_ci(
    oof_df: pd.DataFrame,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    prob_col: str = "prob_raw",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster-aware 95% percentile bootstrap CI across patients, averaged over seeds."""
    df = oof_df.copy()
    if "patient_id" not in df.columns:
        df["patient_id"] = df["image_id"].astype(str)
    if "seed" not in df.columns:
        df["seed"] = 0

    df_by_seed = {int(s): g.reset_index(drop=True) for s, g in df.groupby("seed")}
    first_df = next(iter(df_by_seed.values()))
    clusters = sorted(first_df["patient_id"].astype(str).unique().tolist())
    cluster_label = {
        pid: int(grp["label"].iloc[0])
        for pid, grp in first_df.groupby("patient_id", sort=False)
    }

    point = float(
        np.mean([
            metric_fn(
                sdf["label"].to_numpy(dtype=np.int64),
                sdf[prob_col].to_numpy(dtype=np.float64),
            )
            for sdf in df_by_seed.values()
        ])
    )

    # Fast pre-indexed lookup per seed & patient cluster
    indexed: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for s, sdf in df_by_seed.items():
        indexed[s] = {
            str(pid): (
                grp["label"].to_numpy(dtype=np.int64),
                grp[prob_col].to_numpy(dtype=np.float64),
            )
            for pid, grp in sdf.groupby("patient_id", sort=False)
        }

    rng = np.random.default_rng(seed)
    n_c = len(clusters)
    cluster_arr = np.asarray(clusters, dtype=object)
    cluster_y = np.asarray([cluster_label[c] for c in clusters], dtype=np.int64)

    boot_vals = []
    attempts = 0
    while len(boot_vals) < n_boot and attempts < n_boot * 5:
        attempts += 1
        idx = rng.integers(0, n_c, size=n_c)
        sampled_y_check = cluster_y[idx]
        if not (np.any(sampled_y_check == 0) and np.any(sampled_y_check == 1)):
            continue
        sampled_c = cluster_arr[idx]
        seed_scores = []
        for s, cmap in indexed.items():
            yb = np.concatenate([cmap[c][0] for c in sampled_c])
            pb = np.concatenate([cmap[c][1] for c in sampled_c])
            seed_scores.append(metric_fn(yb, pb))
        boot_vals.append(float(np.mean(seed_scores)))

    arr = np.asarray(boot_vals, dtype=np.float64)
    lo, hi = np.nanpercentile(arr, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_bootstrap_delta(
    oof_treat: pd.DataFrame,
    oof_base: pd.DataFrame,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    prob_col: str = "prob_raw",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired cluster bootstrap 95% CI for Δ = Metric(treat) - Metric(base) on identical patients & seeds."""
    df_t = oof_treat.copy()
    df_b = oof_base.copy()
    for d in (df_t, df_b):
        if "patient_id" not in d.columns:
            d["patient_id"] = d["image_id"].astype(str)
        if "seed" not in d.columns:
            d["seed"] = 0

    seeds_t = sorted(df_t["seed"].unique().tolist())
    seeds_b = sorted(df_b["seed"].unique().tolist())
    if seeds_t != seeds_b:
        raise ValueError(f"Mismatched seeds between treat {seeds_t} and base {seeds_b}")

    idx_t: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    idx_b: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    point_deltas = []

    for s in seeds_t:
        st = df_t[df_t["seed"] == s]
        sb = df_b[df_b["seed"] == s]
        mt = metric_fn(st["label"].to_numpy(dtype=np.int64), st[prob_col].to_numpy(dtype=np.float64))
        mb = metric_fn(sb["label"].to_numpy(dtype=np.int64), sb[prob_col].to_numpy(dtype=np.float64))
        point_deltas.append(mt - mb)
        idx_t[int(s)] = {
            str(pid): (g["label"].to_numpy(dtype=np.int64), g[prob_col].to_numpy(dtype=np.float64))
            for pid, g in st.groupby("patient_id", sort=False)
        }
        idx_b[int(s)] = {
            str(pid): (g["label"].to_numpy(dtype=np.int64), g[prob_col].to_numpy(dtype=np.float64))
            for pid, g in sb.groupby("patient_id", sort=False)
        }

    first_st = df_t[df_t["seed"] == seeds_t[0]]
    clusters = sorted(first_st["patient_id"].astype(str).unique().tolist())
    cluster_arr = np.asarray(clusters, dtype=object)
    cluster_y = np.asarray(
        [int(first_st[first_st["patient_id"].astype(str) == c]["label"].iloc[0]) for c in clusters],
        dtype=np.int64,
    )

    rng = np.random.default_rng(seed)
    n_c = len(clusters)
    deltas = []
    attempts = 0
    while len(deltas) < n_boot and attempts < n_boot * 5:
        attempts += 1
        ridx = rng.integers(0, n_c, size=n_c)
        cy = cluster_y[ridx]
        if not (np.any(cy == 0) and np.any(cy == 1)):
            continue
        sc = cluster_arr[ridx]
        seed_d = []
        for s in seeds_t:
            yt = np.concatenate([idx_t[int(s)][c][0] for c in sc])
            pt = np.concatenate([idx_t[int(s)][c][1] for c in sc])
            yb = np.concatenate([idx_b[int(s)][c][0] for c in sc])
            pb = np.concatenate([idx_b[int(s)][c][1] for c in sc])
            seed_d.append(metric_fn(yt, pt) - metric_fn(yb, pb))
        deltas.append(float(np.mean(seed_d)))

    point = float(np.mean(point_deltas))
    lo, hi = np.nanpercentile(np.asarray(deltas, dtype=np.float64), [2.5, 97.5])
    return point, float(lo), float(hi)
