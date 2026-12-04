"""Interactive Streamlit demo for Lymphoscintigraphy Lymphedema Detection & Explainability."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
import streamlit as st
import torch

from lymphoscint.data import IMAGE_SIZE, get_transforms, load_metadata, load_raw_grayscale, pad_and_resize_rgb
from lymphoscint.explain import compute_gradcam_overlay
from lymphoscint.metrics import cross_fit_temperature, softmax_probs
from lymphoscint.models import ARCH_SPECS, build_model

DATA_META = Path("data/metadata.csv")
RESULTS_DIR = Path("results")
OOF_DIR = RESULTS_DIR / "oof"
CKPT_DIR = RESULTS_DIR / "checkpoints"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

CONFIG_LABELS = {
    "both": "Ağırlıklı + Artırmalı (both)",
    "raw": "Ham / Temel (raw)",
}

st.set_page_config(
    page_title="Lenfosintigrafi Lenfödem Tespiti — Canlı Demo",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_data
def load_dataset_meta() -> pd.DataFrame:
    return load_metadata(DATA_META)


@st.cache_data
def load_calibrated_oof(model_name: str, config_name: str, seed: int = 0) -> pd.DataFrame | None:
    path = OOF_DIR / f"{model_name}__{config_name}__seed{seed}.csv"
    if not path.exists():
        return None
    return cross_fit_temperature(pd.read_csv(path))


@st.cache_resource
def load_fold_model(model_name: str, config_name: str, fold_idx: int, seed: int = 0) -> torch.nn.Module | None:
    ckpt_path = CKPT_DIR / f"{model_name}__{config_name}__seed{seed}__fold{fold_idx}.pt"
    if not ckpt_path.exists():
        return None
    device = get_device()
    model = build_model(model_name, pretrained=False).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


def run_single_model_inference(
    model_name: str,
    config_name: str,
    fold_idx: int,
    image_path: Path,
    temperature: float,
) -> dict | None:
    model = load_fold_model(model_name, config_name, fold_idx, seed=0)
    if model is None:
        return None
    device = get_device()
    gray = load_raw_grayscale(image_path)
    x = get_transforms(augment=False, image_size=IMAGE_SIZE)(gray).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    prob_raw = float(softmax_probs(logits, temperature=1.0)[0])
    prob_cal = float(softmax_probs(logits, temperature=temperature)[0])
    pred_cls = int(prob_raw >= 0.5)

    _, _, overlay = compute_gradcam_overlay(
        model=model,
        model_name=model_name,
        image_path=image_path,
        target_class=pred_cls,
        device=device,
    )
    return {
        "display_name": ARCH_SPECS[model_name]["display_name"],
        "prob_raw": prob_raw,
        "prob_cal": prob_cal,
        "temperature": temperature,
        "pred_cls": pred_cls,
        "latency_ms": latency_ms,
        "overlay": overlay,
    }


def main() -> None:
    device = get_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    st.title("🩺 Lenfosintigrafi ile Lenfödem Tespiti — Canlı Demo")
    st.caption(
        f"İstanbul Topkapı Üniversitesi Mezuniyet Projesi (Ömer KAYA) | Donanım: **{gpu_name}** | "
        "⚠️ Yalnızca akademik araştırma amaçlıdır — tıbbi cihaz değildir ve klinik tanı koymaz."
    )

    meta_df = load_dataset_meta()
    n_total = len(meta_df)
    n_pos = int((meta_df["label"] == 1).sum())
    n_neg = int((meta_df["label"] == 0).sum())

    with st.sidebar:
        st.header("Deney Ayarları")
        config_name = st.selectbox(
            "Model Konfigürasyonu",
            options=list(CONFIG_LABELS.keys()),
            format_func=lambda k: CONFIG_LABELS[k],
            index=0,
        )
        st.markdown(
            """
            **Hızlı İpucu:**
            - `Ağırlıklı + Artırmalı (both)` ile `Ham / Temel (raw)` arasında geçiş yaparak
              ham **ResNet50**'nin çoğunluk sınıfına nasıl çöktüğünü ve **DenseNet121 / EfficientNetB0**
              kalibrasyon farkını canlı görebilirsiniz.
            """
        )
        st.divider()
        st.metric("Veri Seti", f"{n_total} Görüntü", f"{n_pos} Lenfödem / {n_neg} Sağlam")
        st.metric("Toplam Eğitim", "180 Katman", "3 Model × 4 Ayar × 3 Tohum × 5 Kat")

    tab_live, tab_results, tab_data = st.tabs([
        "🔍 Canlı Tahmin & Grad-CAM",
        "📊 Deney Sonuçları (Ç2 / Ç3 / Ç4)",
        f"🗂️ Veri Seti Gezgini ({n_total} Tarama)",
    ])

    with tab_live:
        mode = st.radio(
            "Görüntü Kaynağı",
            [f"Kayıtlı Test Taramaları ({n_total} Held-Out)", "Özel Görüntü Yükle (PNG / JPG / DICOM)"],
            horizontal=True,
        )

        selected_path: Path | None = None
        selected_id: str | None = None
        true_label: int | None = None
        clinical_note: str = ""

        if mode.startswith("Kayıtlı"):
            col_f1, col_f2 = st.columns([1, 2])
            with col_f1:
                cls_filter = st.selectbox("Sınıf Filtresi", [f"Tümü ({n_total})", f"Lenfödem ({n_pos})", f"Sağlam ({n_neg})"])
            filt_df = meta_df.copy()
            if cls_filter.startswith("Lenfödem"):
                filt_df = filt_df[filt_df["label"] == 1]
            elif cls_filter.startswith("Sağlam"):
                filt_df = filt_df[filt_df["label"] == 0]

            options = filt_df["image_id"].tolist()
            default_idx = options.index("LS_039") if "LS_039" in options else 0
            label_map = {
                r["image_id"]: (
                    f"{r['image_id']} | {'Lenfödem (1)' if int(r['label']) == 1 else 'Sağlam (0)'} "
                    f"| {str(r.get('clinical_note', ''))[:65]}"
                )
                for _, r in filt_df.iterrows()
            }
            with col_f2:
                selected_id = st.selectbox("Tarama Seçin", options, index=default_idx, format_func=lambda i: label_map[i])

            row = meta_df[meta_df["image_id"] == selected_id].iloc[0]
            selected_path = Path(row["resolved_path"])
            true_label = int(row["label"])
            clinical_note = str(row.get("clinical_note", ""))
        else:
            uploaded = st.file_uploader("Lenfosintigrafi görüntüsü yükleyin", type=["png", "jpg", "jpeg", "dcm"])
            if uploaded is not None:
                suffix = Path(uploaded.name).suffix or ".png"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(uploaded.getbuffer())
                tmp.close()
                selected_path = Path(tmp.name)
                selected_id = uploaded.name

        if selected_path is not None:
            if true_label is not None:
                badge = "🔴 Gerçek Etiket: **Lenfödem (1)**" if true_label == 1 else "🟢 Gerçek Etiket: **Sağlam (0)**"
                st.info(f"**{selected_id}** — {badge}  \n*Klinik Not:* {clinical_note}")

            gray = load_raw_grayscale(selected_path)
            rgb_pil, _ = pad_and_resize_rgb(gray, size=IMAGE_SIZE)

            cols = st.columns(4)
            with cols[0]:
                st.subheader("Ön İşlenmiş Görüntü")
                st.image(np.asarray(rgb_pil), caption=f"{selected_id} (224×224)", use_container_width=True)
                st.caption("Kenar medyan dolgulu gri tonlama")

            for idx, m_name in enumerate(ARCH_SPECS.keys(), start=1):
                oof_df = load_calibrated_oof(m_name, config_name, seed=0)
                fold_idx = 0
                temp_val = 1.0
                if oof_df is not None:
                    if selected_id in set(oof_df["image_id"].astype(str)):
                        mrow = oof_df[oof_df["image_id"].astype(str) == selected_id].iloc[0]
                        fold_idx = int(mrow["fold"])
                        temp_val = float(mrow["temperature_crossfit"])
                    else:
                        temp_val = float(oof_df["temperature_crossfit"].mean())

                out = run_single_model_inference(m_name, config_name, fold_idx, selected_path, temp_val)
                with cols[idx]:
                    st.subheader(ARCH_SPECS[m_name]["display_name"])
                    if out is None:
                        st.warning("Ağırlık dosyası bulunamadı.")
                        continue
                    pred_txt = "Lenfödem (1)" if out["pred_cls"] == 1 else "Sağlam (0)"
                    verdict = ""
                    if true_label is not None:
                        verdict = " ✅" if out["pred_cls"] == true_label else " ❌"
                    st.image(
                        out["overlay"],
                        caption=f"Grad-CAM (Katman {fold_idx} Held-Out)",
                        use_container_width=True,
                    )
                    st.markdown(f"**Tahmin:** {pred_txt}{verdict}")
                    c1, c2 = st.columns(2)
                    c1.metric("Ham Olasılık", f"{out['prob_raw']:.3f}")
                    c2.metric("Kalibreli (TS)", f"{out['prob_cal']:.3f}", f"T={out['temperature']:.2f}")
                    st.caption(f"Çıkarım süresi: `{out['latency_ms']:.1f} ms` ({device.type.upper()})")

    with tab_results:
        st.subheader("Ç2 — Temel Sınıflandırma Sonuçları (3 Tohum Ortalaması ± SS)")
        if (TABLES_DIR / "table_classification.md").exists():
            st.markdown((TABLES_DIR / "table_classification.md").read_text(encoding="utf-8"))

        c_roc, c_cm = st.columns(2)
        if (FIGURES_DIR / "fig_roc_curves.png").exists():
            c_roc.image(str(FIGURES_DIR / "fig_roc_curves.png"), caption="ROC Eğrileri", use_container_width=True)
        if (FIGURES_DIR / "fig_confusion_matrices.png").exists():
            c_cm.image(str(FIGURES_DIR / "fig_confusion_matrices.png"), caption="Ortalama Karışıklık Matrisleri", use_container_width=True)

        st.divider()
        st.subheader("Ç3 — Dengesizlik Müdahaleleri ve Bootstrap %95 Güven Aralıkları")
        if (TABLES_DIR / "table_imbalance_delta.md").exists():
            st.markdown((TABLES_DIR / "table_imbalance_delta.md").read_text(encoding="utf-8"))
        if (FIGURES_DIR / "fig_imbalance_deltas.png").exists():
            st.image(str(FIGURES_DIR / "fig_imbalance_deltas.png"), use_container_width=True)

        st.divider()
        st.subheader("Ç4 — Olasılık Kalibrasyonu, Grad-CAM ve Verimlilik")
        if (TABLES_DIR / "table_calibration.md").exists():
            st.markdown((TABLES_DIR / "table_calibration.md").read_text(encoding="utf-8"))
        if (FIGURES_DIR / "fig_reliability_diagrams_both.png").exists():
            st.image(str(FIGURES_DIR / "fig_reliability_diagrams_both.png"), caption="Güvenilirlik Diyagramları (Ağırlıklı + Artırmalı)", use_container_width=True)
        if (TABLES_DIR / "table_efficiency.md").exists():
            st.markdown((TABLES_DIR / "table_efficiency.md").read_text(encoding="utf-8"))
        if (FIGURES_DIR / "fig_gradcam_grid.png").exists():
            st.image(str(FIGURES_DIR / "fig_gradcam_grid.png"), caption="TP / TN / FP / FN Grad-CAM Özeti", use_container_width=True)

    with tab_data:
        st.subheader(f"{n_total} Gerçek NIH Open-i / PMC Lenfosintigrafi Taraması")
        show_cols = [c for c in ["image_id", "label", "extremity", "pmcid", "source_figure", "license", "clinical_note"] if c in meta_df.columns]
        st.dataframe(meta_df[show_cols], use_container_width=True, height=520)


if __name__ == "__main__":
    main()
