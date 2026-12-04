"""Unit and edge-case tests for classification, calibration, and bootstrap metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from lymphoscint.metrics import (
    bootstrap_ci,
    brier_score,
    classification_metrics,
    cross_fit_temperature,
    ece,
    fit_temperature,
    majority_baseline_metrics,
    nll_from_logits,
    paired_bootstrap_delta,
    softmax_probs,
)


def test_classification_metrics_matches_sklearn() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 1, 0, 1])
    p = np.array([0.9, 0.8, 0.4, 0.7, 0.2, 0.6, 0.1, 0.95, 0.3, 0.2])
    pred = (p >= 0.5).astype(int)

    m = classification_metrics(y, p, thr=0.5)
    assert np.isclose(m["accuracy"], accuracy_score(y, pred))
    assert np.isclose(m["precision"], precision_score(y, pred))
    assert np.isclose(m["recall"], recall_score(y, pred))
    assert np.isclose(m["f1"], f1_score(y, pred))
    assert np.isclose(m["roc_auc"], roc_auc_score(y, p))
    assert np.isclose(m["mcc"], matthews_corrcoef(y, pred))
    # True negatives: indices 4, 6, 8 -> 3 out of 4 negatives
    assert np.isclose(m["specificity"], 3.0 / 4.0)
    assert m["confusion_matrix"] == [[3, 1], [2, 4]]


def test_majority_baseline_50_10() -> None:
    y = np.array([1] * 50 + [0] * 10)
    m = majority_baseline_metrics(y)
    assert np.isclose(m["accuracy"], 50.0 / 60.0)
    assert np.isclose(m["recall"], 1.0)
    assert np.isclose(m["specificity"], 0.0)
    assert np.isclose(m["roc_auc"], 0.5)
    assert np.isclose(m["mcc"], 0.0)
    assert m["tn"] == 0 and m["fp"] == 10 and m["fn"] == 0 and m["tp"] == 50


def test_metrics_edge_cases() -> None:
    with pytest.raises(ValueError):
        classification_metrics([], [])
    with pytest.raises(ValueError):
        classification_metrics([1, 0], [0.5])
    with pytest.raises(ValueError):
        softmax_probs(np.zeros((2, 2)), temperature=0.0)

    # Single-class input: no division-by-zero crash, ROC-AUC is NaN
    m_single = classification_metrics([1, 1, 1], [0.1, 0.2, 0.3])
    assert m_single["specificity"] == 0.0
    assert m_single["precision"] == 0.0
    assert np.isnan(m_single["roc_auc"])


def test_brier_and_hand_computed_ece() -> None:
    assert np.isclose(brier_score([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]), 0.0)
    assert np.isclose(brier_score([1, 0], [0.0, 1.0]), 1.0)

    # Hand-computed 5-bin positive ECE:
    # p=[0.9, 0.9, 0.1, 0.1], y=[1, 0, 0, 0]
    # Bin [0.0, 0.2]: count=2, mean_p=0.1, emp=0.0 -> gap=0.1
    # Bin (0.8, 1.0]: count=2, mean_p=0.9, emp=0.5 -> gap=0.4
    # Weighted sum = 0.5*0.1 + 0.5*0.4 = 0.25
    val_pos = ece([1, 0, 0, 0], [0.9, 0.9, 0.1, 0.1], n_bins=5, mode="positive")
    assert np.isclose(val_pos, 0.25)

    # Confidence mode: all 4 have confidence 0.9, accuracy = 3/4 = 0.75 -> |0.75 - 0.90| = 0.15
    val_conf = ece([1, 0, 0, 0], [0.9, 0.9, 0.1, 0.1], n_bins=5, mode="confidence")
    assert np.isclose(val_conf, 0.15)


def test_temperature_scaling_reduces_nll_and_ece_on_overconfident_logits() -> None:
    rng = np.random.default_rng(7)
    n = 60
    y = np.array([1] * 50 + [0] * 10)
    # Create noisy logits (~75% accurate) inflated by 6x so probabilities are ~0.999 even when wrong
    correct = rng.random(n) < 0.75
    signed = np.where(y == 1, 1.0, -1.0) * np.where(correct, 1.0, -1.0)
    logits = np.stack([-3.0 * signed, 3.0 * signed], axis=1)

    t_opt = fit_temperature(logits, y)
    assert t_opt > 1.5
    assert nll_from_logits(logits, y, temperature=t_opt) < nll_from_logits(logits, y, temperature=1.0)

    p_before = softmax_probs(logits, temperature=1.0)
    p_after = softmax_probs(logits, temperature=t_opt)
    assert ece(y, p_after, n_bins=5) < ece(y, p_before, n_bins=5)
    assert brier_score(y, p_after) < brier_score(y, p_before)

    # Cross-fitted OOF calibration check
    oof = pd.DataFrame({
        "fold": np.tile(np.arange(5), 12),
        "image_id": [f"IM_{i}" for i in range(n)],
        "patient_id": [f"P_{i}" for i in range(n)],
        "label": y,
        "logit_0": logits[:, 0],
        "logit_1": logits[:, 1],
        "prob_raw": p_before,
    })
    cal_oof = cross_fit_temperature(oof)
    assert ece(cal_oof["label"], cal_oof["prob_cal_crossfit"], n_bins=5) < ece(cal_oof["label"], cal_oof["prob_raw"], n_bins=5)


def test_cluster_bootstrap_and_paired_delta() -> None:
    y = np.array([1] * 50 + [0] * 10)
    p_base = np.array([0.9] * 48 + [0.3] * 2 + [0.8] * 8 + [0.2] * 2)  # spec = 0.2
    p_treat = np.array([0.9] * 46 + [0.3] * 4 + [0.8] * 3 + [0.2] * 7)  # spec = 0.7

    base_df = pd.DataFrame({
        "seed": 0,
        "image_id": [f"I_{i}" for i in range(60)],
        "patient_id": [f"P_{i // 2}" for i in range(60)],
        "label": y,
        "prob_raw": p_base,
    })
    treat_df = base_df.copy()
    treat_df["prob_raw"] = p_treat

    spec_fn = lambda yt, pp: float(classification_metrics(yt, pp)["specificity"])
    pt, lo, hi = bootstrap_ci(treat_df, spec_fn, n_boot=400, seed=1)
    assert np.isclose(pt, 0.7)
    assert lo <= pt <= hi

    d_pt, d_lo, d_hi = paired_bootstrap_delta(treat_df, base_df, spec_fn, n_boot=400, seed=1)
    assert np.isclose(d_pt, 0.5)
    assert d_lo > 0.0 and d_lo <= d_pt <= d_hi
