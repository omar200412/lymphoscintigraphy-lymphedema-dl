# Sınırlı ve Dengesiz Lenfosintigrafi Veri Setlerinde Derin Öğrenme ile Lenfödem Tespiti

İstanbul Topkapı Üniversitesi Yazılım Mühendisliği Mezuniyet Projesi (**Ömer KAYA — 23040301022**) kapsamında geliştirilen tekrarlanabilir deney, olasılık kalibrasyonu ve açıklanabilirlik hattı.

## Proje Özeti
Bu proje, **50 lenfödemli hasta** ve **10 sağlam kontrol** olmak üzere toplam **60 gerçek lenfosintigrafi görüntüsü** üzerinde:
- **Ç1:** Literatür özeti, etik/veri kaynağı çerçevesi ve deney tasarımı ([docs/experiment_design.md](docs/experiment_design.md))
- **Ç2:** `ResNet50`, `DenseNet121` ve `EfficientNetB0` mimarilerinin hasta bazlı 5-katlı katmanlı çapraz doğrulama (`StratifiedGroupKFold`, 48 eğitim / 12 test × 3 rastgele tohum) ile temel sınıflandırma karşılaştırması ve `%83,3` çoğunluk sınıfı temel modeliyle kıyaslanması
- **Ç3:** 4 dengesizlik/sağlamlık konfigürasyonu (`raw`, `weighted`, `augmented`, `both`) için `Specificity`, `Recall` ve `F1` değişimlerinin 2000 tekrarlı eşleştirilmiş bootstrap `%95` güven aralıklarıyla analizi
- **Ç4:** **Temperature Scaling** öncesi ve sonrası `ECE` (5 kutu) ve `Brier Score` kalibrasyon analizi, güvenilirlik diyagramları, doğru/yanlış sınıflandırılan örnekler için **Grad-CAM** ısı haritaları ve GPU/CPU çıkarım süresi (`ms/görüntü`) ölçümü

çıktılarının tamamını uçtan uca üretir.

## Kurulum
Proje `uv` paket yöneticisi ve Python 3.11 + PyTorch CUDA 12.6 ile yapılandırılmıştır:

```powershell
uv sync
uv run pytest -q
```

## Veri Seti Yapısı (`data/metadata.csv`)
`data/` ve `results/` dizinleri hasta/tıbbi görüntü gizliliği gereği `.gitignore` kapsamındadır. `data/metadata.csv` şeması:

| Sütun | Açıklama |
|---|---|
| `image_id` | Benzersiz görüntü kimliği (`LS_001` .. `LS_060`) |
| `file` | `data/` dizinine göreli dosya yolu (`images/LS_001.png` veya `.dcm`) |
| `label` | `1` = Lenfödemli, `0` = Sağlam kontrol |
| `patient_id` | Hasta / vaka kimliği (aynı hastanın görüntüleri aynı katmanda tutulur) |

*(Yalnızca yazılım testi amacıyla sentetik veri üretmek için: `uv run python scripts/make_synthetic_data.py --out-dir data_synthetic`)*

## Deneyleri ve Raporları Çalıştırma

### 1. Hızlı Duman Testi (1 epoch/aşama)
```powershell
uv run python scripts/run_experiments.py --models all --configs all --seeds 0 1 2 --fast
```

### 2. Tam Tez Deneyleri (3 mimari × 4 konfigürasyon × 3 tohum × 5 katman = 180 eğitim)
```powershell
uv run python scripts/run_experiments.py --models all --configs all --seeds 0 1 2
```
*(İç doğrulama alt kümesiyle kalibrasyon için `--calib inner`, varsayılan katmanlar arası sızıntısız kalibrasyon için `--calib crossfit` kullanılır.)*

### 3. Tüm Tez Tablo, Grafik, Grad-CAM ve Hız Ölçümlerini Üretme
```powershell
uv run python scripts/make_report.py
```

Üretilen tüm çıktılar `results/` dizinine kaydedilir:
- `results/tables/table_classification.csv` & `.md` (**Ç2**)
- `results/tables/table_imbalance_delta.csv` & `.md` (**Ç3**)
- `results/tables/table_calibration.csv` & `.md` (**Ç4**)
- `results/tables/table_efficiency.csv` & `.md` (**Ç4**)
- `results/figures/fig_confusion_matrices.png`, `fig_roc_curves.png`, `fig_imbalance_deltas.png`, `fig_reliability_diagrams_raw.png`, `fig_gradcam_grid.png`
- `results/summary_report_tr.md`
