"""Two-phase transfer learning loop with class weighting, controlled augmentation, and inner/crossfit calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold

from lymphoscint.data import LymphoscintDataset, get_transforms
from lymphoscint.models import build_model, set_frozen_bn_eval, set_trainable_phase
from lymphoscint.metrics import fit_temperature, softmax_probs

CONFIG_SPECS: dict[str, dict[str, bool | str]] = {
    "raw": {
        "display_tr": "Ham (Temel)",
        "class_weight": False,
        "augment": False,
    },
    "weighted": {
        "display_tr": "Sınıf Ağırlıklı",
        "class_weight": True,
        "augment": False,
    },
    "augmented": {
        "display_tr": "Veri Artırmalı",
        "class_weight": False,
        "augment": True,
    },
    "both": {
        "display_tr": "Ağırlıklı + Artırmalı",
        "class_weight": True,
        "augment": True,
    },
}


@dataclass(frozen=True)
class TrainSchedule:
    head_epochs: int = 10
    finetune_epochs: int = 15
    head_lr: float = 1e-3
    finetune_lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 8
    allow_hflip: bool = False


FAST_SCHEDULE = TrainSchedule(head_epochs=1, finetune_epochs=1, batch_size=8)
DEFAULT_SCHEDULE = TrainSchedule()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Balanced inverse-frequency class weights: N / (2 * N_c)."""
    y = np.asarray(labels, dtype=np.int64)
    n0 = max(int(np.sum(y == 0)), 1)
    n1 = max(int(np.sum(y == 1)), 1)
    total = float(n0 + n1)
    w0 = total / (2.0 * n0)
    w1 = total / (2.0 * n1)
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    all_logits = []
    all_labels = []
    all_ids: list[str] = []
    for x, y, img_ids in loader:
        x = x.to(device, non_blocking=True)
        out = model(x)
        all_logits.append(out.detach().cpu().numpy())
        all_labels.append(y.numpy())
        all_ids.extend(list(img_ids))
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        all_ids,
    )


def _split_inner_val(train_df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve ~20% inner validation subset stratified by label and grouped by patient_id."""
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(
        sgkf.split(train_df, train_df["label"].values, groups=train_df["patient_id"].values)
    )
    return (
        train_df.iloc[tr_idx].reset_index(drop=True),
        train_df.iloc[val_idx].reset_index(drop=True),
    )


def train_fold(
    model_name: str,
    config_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_idx: int,
    seed: int,
    schedule: TrainSchedule = DEFAULT_SCHEDULE,
    calib_mode: str = "crossfit",
    pretrained: bool = True,
    device: torch.device | None = None,
    save_checkpoint: Path | None = None,
) -> pd.DataFrame:
    """Train one fold using 2-phase fine-tuning and return out-of-fold test predictions."""
    if config_name not in CONFIG_SPECS:
        raise ValueError(f"Unknown config {config_name!r}. Expected one of {list(CONFIG_SPECS)}")
    if calib_mode not in {"crossfit", "inner"}:
        raise ValueError(f"calib_mode must be 'crossfit' or 'inner', got {calib_mode!r}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_seed = seed * 1000 + fold_idx * 17
    seed_everything(run_seed)

    cfg = CONFIG_SPECS[config_name]
    use_weights = bool(cfg["class_weight"])
    use_augment = bool(cfg["augment"])

    if calib_mode == "inner":
        fit_df, inner_val_df = _split_inner_val(train_df, seed=run_seed)
    else:
        fit_df, inner_val_df = train_df, None

    train_ds = LymphoscintDataset(
        fit_df,
        transform=get_transforms(augment=use_augment, allow_hflip=schedule.allow_hflip),
    )
    test_ds = LymphoscintDataset(test_df, transform=get_transforms(augment=False))

    gen = torch.Generator()
    gen.manual_seed(run_seed)
    # Avoid batch size 1 on final batch so BatchNorm in trainable block never fails
    drop_last = (len(train_ds) % schedule.batch_size == 1) and (len(train_ds) > schedule.batch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=schedule.batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=gen,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=schedule.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(model_name, pretrained=pretrained).to(device)
    weight_tensor = compute_class_weights(fit_df["label"].to_numpy(), device) if use_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for phase, n_epochs, lr in [
        ("head", schedule.head_epochs, schedule.head_lr),
        ("last_block", schedule.finetune_epochs, schedule.finetune_lr),
    ]:
        if n_epochs <= 0:
            continue
        set_trainable_phase(model, model_name, phase=phase)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=schedule.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))

        for _ in range(n_epochs):
            model.train()
            set_frozen_bn_eval(model)
            stepped = False
            for x, y, _ in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                old_scale = scaler.get_scale() if use_amp else 1.0
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if (not use_amp) or (scaler.get_scale() >= old_scale):
                    stepped = True
            if stepped:
                scheduler.step()

    if save_checkpoint is not None:
        save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "config_name": config_name,
                "fold": fold_idx,
                "seed": seed,
                "state_dict": model.state_dict(),
            },
            save_checkpoint,
        )

    test_logits, test_labels, test_ids = predict_logits(model, test_loader, device)
    prob_raw = softmax_probs(test_logits, temperature=1.0)

    pid_map = dict(zip(test_df["image_id"].astype(str), test_df["patient_id"].astype(str)))
    out = pd.DataFrame({
        "model": model_name,
        "config": config_name,
        "seed": int(seed),
        "fold": int(fold_idx),
        "image_id": test_ids,
        "patient_id": [pid_map[i] for i in test_ids],
        "label": test_labels.astype(int),
        "logit_0": test_logits[:, 0].astype(float),
        "logit_1": test_logits[:, 1].astype(float),
        "prob_raw": prob_raw.astype(float),
    })

    if calib_mode == "inner" and inner_val_df is not None:
        val_ds = LymphoscintDataset(inner_val_df, transform=get_transforms(augment=False))
        val_loader = DataLoader(val_ds, batch_size=schedule.batch_size, shuffle=False, num_workers=0)
        val_logits, val_labels, _ = predict_logits(model, val_loader, device)
        t_inner = fit_temperature(val_logits, val_labels)
        out["temperature_inner"] = t_inner
        out["prob_cal_inner"] = softmax_probs(test_logits, temperature=t_inner)

    return out
