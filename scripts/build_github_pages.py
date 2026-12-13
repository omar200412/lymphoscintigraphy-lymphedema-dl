"""Build a self-contained static interactive GitHub Pages site in `_gh_pages/`."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import torch

from lymphoscint.data import IMAGE_SIZE, load_metadata, load_raw_grayscale, pad_and_resize_rgb
from lymphoscint.explain import compute_gradcam_overlay
from lymphoscint.metrics import cross_fit_temperature
from lymphoscint.models import ARCH_SPECS, build_model

SHOWCASE_IDS = [
    # 6 Lymphedema (lower & upper, TP + FN)
    "LS_039", "LS_001", "LS_004", "LS_007", "LS_068", "LS_086",
    # 6 Healthy (lower & upper, TN + FP)
    "LS_051", "LS_054", "LS_060", "LS_061", "LS_062", "LS_063",
]

CONFIGS = ["both", "raw"]
MODELS = list(ARCH_SPECS.keys())


def md_table_to_html(md_text: str) -> str:
    lines = [ln.strip() for ln in md_text.strip().splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return ""
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(cells)
    th = "".join(f"<th>{h}</th>" for h in headers)
    body_rows = []
    for r in rows:
        tds = "".join(f"<td>{c}</td>" for c in r)
        body_rows.append(f"<tr>{tds}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def main() -> None:
    out_dir = Path("_gh_pages")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fig_out = out_dir / "assets" / "figures"
    scan_out = out_dir / "assets" / "scans"
    fig_out.mkdir(parents=True)
    scan_out.mkdir(parents=True)

    # 1. Copy 300-DPI thesis figures
    for fig in Path("results/figures").glob("*.png"):
        shutil.copy2(fig, fig_out / fig.name)

    meta_df = load_metadata(Path("data/metadata.csv"))
    meta_map = meta_df.set_index("image_id").to_dict(orient="index")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Load OOFs + generate held-out Grad-CAMs for showcase scans across `both` and `raw`
    oof_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for m in MODELS:
        for cfg in CONFIGS:
            p = Path("results/oof") / f"{m}__{cfg}__seed0.csv"
            oof_cache[(m, cfg)] = cross_fit_temperature(pd.read_csv(p)).set_index("image_id")

    model_cache: dict[tuple[str, str, int], torch.nn.Module] = {}

    def get_model(m: str, cfg: str, fold: int) -> torch.nn.Module:
        key = (m, cfg, fold)
        if key not in model_cache:
            net = build_model(m, pretrained=False).to(device)
            ckpt = torch.load(f"results/checkpoints/{m}__{cfg}__seed0__fold{fold}.pt", map_location=device, weights_only=True)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            model_cache[key] = net
        return model_cache[key]

    showcase_records = []
    for img_id in SHOWCASE_IDS:
        if img_id not in meta_map:
            continue
        info = meta_map[img_id]
        img_path = Path(info["resolved_path"])
        gray = load_raw_grayscale(img_path)
        rgb_pil, _ = pad_and_resize_rgb(gray, size=IMAGE_SIZE)
        orig_rel = f"assets/scans/{img_id}_orig.png"
        rgb_pil.save(out_dir / orig_rel)

        preds_by_cfg = {}
        for cfg in CONFIGS:
            preds_by_cfg[cfg] = {}
            for m in MODELS:
                row = oof_cache[(m, cfg)].loc[img_id]
                fold = int(row["fold"])
                p_raw = float(row["prob_raw"])
                p_cal = float(row["prob_cal_crossfit"])
                temp = float(row["temperature_crossfit"])
                pred_cls = int(p_raw >= 0.5)

                net = get_model(m, cfg, fold)
                _, _, overlay = compute_gradcam_overlay(net, m, img_path, pred_cls, device)
                cam_rel = f"assets/scans/{img_id}_{m}_{cfg}.png"
                Image.fromarray(overlay).save(out_dir / cam_rel)

                preds_by_cfg[cfg][m] = {
                    "display": ARCH_SPECS[m]["display_name"],
                    "fold": fold,
                    "prob_raw": round(p_raw, 3),
                    "prob_cal": round(p_cal, 3),
                    "temperature": round(temp, 2),
                    "pred": pred_cls,
                    "cam": cam_rel,
                }

        showcase_records.append({
            "id": img_id,
            "label": int(info["label"]),
            "extremity": str(info.get("extremity", "")),
            "pmcid": str(info.get("pmcid", "")),
            "note": str(info.get("clinical_note", "")),
            "orig": orig_rel,
            "preds": preds_by_cfg,
        })
        print(f"Processed showcase scan {img_id}")

    # 3. Load thesis tables as HTML
    t_cls = md_table_to_html(Path("results/tables/table_classification.md").read_text(encoding="utf-8"))
    t_del = md_table_to_html(Path("results/tables/table_imbalance_delta.md").read_text(encoding="utf-8"))
    t_cal = md_table_to_html(Path("results/tables/table_calibration.md").read_text(encoding="utf-8"))
    t_eff = md_table_to_html(Path("results/tables/table_efficiency.md").read_text(encoding="utf-8"))

    # 4. Dataset rows for provenance tab
    ds_rows = []
    for _, r in meta_df.iterrows():
        ds_rows.append({
            "id": str(r["image_id"]),
            "label": int(r["label"]),
            "extremity": str(r.get("extremity", "")),
            "pmcid": str(r.get("pmcid", "")),
            "license": str(r.get("license", "")),
            "note": str(r.get("clinical_note", "")),
        })

    payload = json.dumps({"showcase": showcase_records, "dataset": ds_rows}, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Lenfosintigrafi ile Lenfödem Tespiti — Mezuniyet Projesi</title>
  <style>
    :root {{
      --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3;
      --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --red: #f85149; --amber: #d29922;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
    .container {{ max-width: 1240px; margin: 0 auto; padding: 28px 20px 64px; }}
    header {{ border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 24px; }}
    h1 {{ margin: 0 0 8px; font-size: 1.75rem; }}
    .subtitle {{ color: var(--muted); font-size: 0.95rem; margin: 0 0 12px; }}
    .disclaimer {{ background: rgba(210,153,34,0.12); border: 1px solid rgba(210,153,34,0.4); color: #e3b341; padding: 10px 14px; border-radius: 8px; font-size: 0.88rem; }}
    .links {{ margin-top: 12px; display: flex; flex-wrap: wrap; gap: 10px; }}
    .btn {{ display: inline-block; padding: 7px 14px; border-radius: 6px; text-decoration: none; font-size: 0.88rem; font-weight: 600; border: 1px solid var(--border); color: var(--text); background: var(--card); }}
    .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
    .btn-primary {{ background: #1f6feb; border-color: #1f6feb; color: #fff; }}
    .btn-primary:hover {{ background: #388bfd; color: #fff; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 26px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
    .kpi .label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 1.45rem; font-weight: 700; margin: 4px 0 2px; color: var(--accent); }}
    .kpi .sub {{ font-size: 0.82rem; color: var(--muted); }}
    .tabs {{ display: flex; gap: 8px; border-bottom: 1px solid var(--border); margin-bottom: 22px; flex-wrap: wrap; }}
    .tab-btn {{ background: none; border: none; color: var(--muted); padding: 10px 16px; font-size: 0.95rem; font-weight: 600; cursor: pointer; border-bottom: 2px solid transparent; }}
    .tab-btn.active {{ color: var(--text); border-bottom-color: var(--accent); }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 14px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 18px; align-items: end; }}
    .ctrl-group {{ display: flex; flex-direction: column; gap: 6px; min-width: 210px; flex: 1; }}
    .ctrl-group label {{ font-size: 0.82rem; color: var(--muted); font-weight: 600; }}
    select, input[type="text"] {{ background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; font-size: 0.92rem; }}
    .case-banner {{ background: rgba(88,166,255,0.1); border: 1px solid rgba(88,166,255,0.35); border-radius: 8px; padding: 12px 16px; margin-bottom: 18px; }}
    .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; }}
    .model-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; text-align: center; }}
    .model-card h3 {{ margin: 0 0 10px; font-size: 1.05rem; }}
    .model-card img {{ width: 100%; max-width: 240px; border-radius: 6px; border: 1px solid var(--border); cursor: zoom-in; }}
    .metrics-row {{ display: flex; justify-content: space-around; margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }}
    .m-val {{ font-size: 1.25rem; font-weight: 700; }}
    .m-lbl {{ font-size: 0.75rem; color: var(--muted); }}
    .badge-ok {{ color: var(--green); font-weight: 700; }}
    .badge-err {{ color: var(--red); font-weight: 700; }}
    .section-title {{ margin: 28px 0 12px; font-size: 1.2rem; border-left: 4px solid var(--accent); padding-left: 10px; }}
    .table-wrap {{ overflow-x: auto; background: var(--card); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 18px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
    th {{ background: #1c2128; color: var(--accent); font-weight: 600; }}
    tr:hover td {{ background: rgba(88,166,255,0.05); }}
    .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; margin-bottom: 22px; }}
    .fig-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
    .fig-card img {{ width: 100%; border-radius: 6px; background: #fff; cursor: zoom-in; }}
    .fig-card p {{ margin: 8px 0 0; font-size: 0.86rem; color: var(--muted); text-align: center; }}
    .modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 999; justify-content: center; align-items: center; padding: 24px; cursor: zoom-out; }}
    .modal.open {{ display: flex; }}
    .modal img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; background: #fff; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🩺 Sınırlı ve Dengesiz Lenfosintigrafi Veri Setlerinde Derin Öğrenme ile Lenfödem Tespiti</h1>
      <p class="subtitle">İstanbul Topkapı Üniversitesi — Yazılım Mühendisliği Mezuniyet Projesi | Hazırlayan: <strong>Ömer KAYA (23040301022)</strong></p>
      <div class="disclaimer">⚠️ Bu çalışma yalnızca akademik araştırma ve yöntem karşılaştırma amaçlıdır; tıbbi cihaz değildir ve klinik tanı koymaz.</div>
      <div class="links">
        <a class="btn btn-primary" href="https://github.com/omar200412/lymphoscintigraphy-lymphedema-dl" target="_blank">GitHub Kaynak Kodu</a>
        <a class="btn" href="https://github.com/omar200412/lymphoscintigraphy-lymphedema-dl/blob/main/docs/tez_raporu_taslagi.md" target="_blank">Tez Raporu Taslağı</a>
        <a class="btn" href="https://github.com/omar200412/lymphoscintigraphy-lymphedema-dl/blob/main/docs/experiment_design.md" target="_blank">Deney Tasarımı (Ç1)</a>
        <a class="btn" href="https://github.com/omar200412/lymphoscintigraphy-lymphedema-dl/blob/main/docs/literatur_ozeti_C1.md" target="_blank">Literatür Özeti (Ç1)</a>
        <a class="btn" href="https://github.com/omar200412/lymphoscintigraphy-lymphedema-dl/blob/main/docs/sunum_plani.md" target="_blank">Savunma Sunumu Planı</a>
      </div>
    </header>

    <section class="kpis">
      <div class="kpi"><div class="label">Veri Seti (NIH Open-i)</div><div class="val">90 Tarama</div><div class="sub">75 Lenfödem / 15 Sağlam (5:1 oran)</div></div>
      <div class="kpi"><div class="label">Deney Matrisi</div><div class="val">180 Eğitim</div><div class="sub">3 Mimari × 4 Ayar × 3 Tohum × 5 Katman</div></div>
      <div class="kpi"><div class="label">En Yüksek ROC-AUC</div><div class="val">0.844 ± 0.057</div><div class="sub">EfficientNetB0 (Ağırlıklı + Artırmalı)</div></div>
      <div class="kpi"><div class="label">Kalibrasyon (TS)</div><div class="val">11 / 12 Düşüş</div><div class="sub">En düşük ECE: 0.0221 (DenseNet121)</div></div>
      <div class="kpi"><div class="label">Çıkarım Hızı</div><div class="val">9.26 ms GPU</div><div class="sub">19.42 ms CPU (EfficientNetB0, 15.3 MB)</div></div>
    </section>

    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('live', this)">🔍 Etkileşimli Tahmin & Grad-CAM</button>
      <button class="tab-btn" onclick="switchTab('results', this)">📊 Deney Sonuçları (Ç2 / Ç3 / Ç4)</button>
      <button class="tab-btn" onclick="switchTab('dataset', this)">🗂️ Veri Seti Kaynakçası (90 Tarama)</button>
    </div>

    <div id="tab-live" class="tab-panel active">
      <div class="controls">
        <div class="ctrl-group">
          <label for="cfgSelect">Model Konfigürasyonu</label>
          <select id="cfgSelect" onchange="renderCase()">
            <option value="both">Ağırlıklı + Artırmalı (both) — Önerilen</option>
            <option value="raw">Ham / Temel (raw) — Dengesizlik Etkisi</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label for="clsFilter">Sınıf Filtresi</label>
          <select id="clsFilter" onchange="populateScans()">
            <option value="all">Tümü (12 Temsilci Test Vakası)</option>
            <option value="1">Lenfödem (6 Vaka)</option>
            <option value="0">Sağlam / Kontrol (6 Vaka)</option>
          </select>
        </div>
        <div class="ctrl-group" style="flex:2;">
          <label for="scanSelect">Test Katmanı Taraması Seçin (Held-Out)</label>
          <select id="scanSelect" onchange="renderCase()"></select>
        </div>
      </div>
      <div id="caseBanner" class="case-banner"></div>
      <div id="cardsGrid" class="grid-4"></div>
    </div>

    <div id="tab-results" class="tab-panel">
      <h2 class="section-title">Ç2 — Temel Sınıflandırma Performansı ve %83,3 Çoğunluk Temel Modeli</h2>
      {t_cls}
      <div class="fig-grid">
        <div class="fig-card"><img src="assets/figures/fig_roc_curves.png" onclick="openZoom(this.src)" /><p>ROC Eğrileri Karşılaştırması (3 Tohum Ortalaması)</p></div>
        <div class="fig-card"><img src="assets/figures/fig_confusion_matrices.png" onclick="openZoom(this.src)" /><p>Ortalama Karışıklık Matrisleri (Ağırlıklı + Artırmalı)</p></div>
      </div>

      <h2 class="section-title">Ç3 — Dengesizlik Müdahaleleri ve 2.000× Eşleştirilmiş Bootstrap %95 GA</h2>
      {t_del}
      <div class="fig-card" style="margin-bottom:22px;"><img src="assets/figures/fig_imbalance_deltas.png" onclick="openZoom(this.src)" /><p>Ham Modele Göre Δ Specificity, Δ Recall ve Δ F1 Değişimleri (%95 GA)</p></div>

      <h2 class="section-title">Ç4 — Olasılık Kalibrasyonu (Temperature Scaling), Verimlilik ve Grad-CAM</h2>
      {t_cal}
      <div class="fig-grid">
        <div class="fig-card"><img src="assets/figures/fig_reliability_diagrams_both.png" onclick="openZoom(this.src)" /><p>Güvenilirlik Diyagramları — Ağırlıklı + Artırmalı</p></div>
        <div class="fig-card"><img src="assets/figures/fig_reliability_diagrams_raw.png" onclick="openZoom(this.src)" /><p>Güvenilirlik Diyagramları — Ham (Temel)</p></div>
      </div>
      {t_eff}
      <div class="fig-card"><img src="assets/figures/fig_gradcam_grid.png" onclick="openZoom(this.src)" /><p>TP / TN / FP / FN Held-Out Grad-CAM Isı Haritaları Özeti</p></div>
    </div>

    <div id="tab-dataset" class="tab-panel">
      <div class="controls">
        <div class="ctrl-group">
          <label for="dsSearch">Klinik Not / PMC ID Ara</label>
          <input id="dsSearch" type="text" placeholder="Örn: PMC5548565, upper, normal, backflow..." oninput="renderDataset()" />
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>ID</th><th>Etiket</th><th>Ekstremite</th><th>PMC Makale</th><th>Lisans</th><th>Klinik Not</th></tr></thead>
          <tbody id="dsBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div id="zoomModal" class="modal" onclick="this.classList.remove('open')"><img id="zoomImg" src="" /></div>

  <script>
    const DATA = {payload};
    const MODELS = ["resnet50", "densenet121", "efficientnet_b0"];

    function switchTab(name, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
    }}

    function openZoom(src) {{
      document.getElementById('zoomImg').src = src;
      document.getElementById('zoomModal').classList.add('open');
    }}

    function populateScans() {{
      const f = document.getElementById('clsFilter').value;
      const sel = document.getElementById('scanSelect');
      sel.innerHTML = '';
      DATA.showcase.filter(s => f === 'all' || String(s.label) === f).forEach(s => {{
        const opt = document.createElement('option');
        opt.value = s.id;
        const lbl = s.label === 1 ? 'Lenfödem (1)' : 'Sağlam (0)';
        opt.textContent = `${{s.id}} | ${{lbl}} | ${{s.note.slice(0, 62)}}`;
        sel.appendChild(opt);
      }});
      renderCase();
    }}

    function renderCase() {{
      const id = document.getElementById('scanSelect').value;
      const cfg = document.getElementById('cfgSelect').value;
      const rec = DATA.showcase.find(s => s.id === id);
      if (!rec) return;

      const lblBadge = rec.label === 1 ? '🔴 Gerçek Etiket: <strong>Lenfödem (1)</strong>' : '🟢 Gerçek Etiket: <strong>Sağlam (0)</strong>';
      document.getElementById('caseBanner').innerHTML =
        `<strong>${{rec.id}}</strong> (${{rec.pmcid}}) — ${{lblBadge}}<br/><span style="color:#8b949e;font-size:0.9rem;">Klinik Not: ${{rec.note}}</span>`;

      let html = `
        <div class="model-card">
          <h3>Ön İşlenmiş Görüntü</h3>
          <img src="${{rec.orig}}" onclick="openZoom(this.src)" />
          <p style="color:#8b949e;font-size:0.84rem;margin-top:10px;">${{rec.id}} (224×224)<br/>Kenar medyan dolgulu gri tonlama</p>
        </div>`;

      MODELS.forEach(m => {{
        const p = rec.preds[m] ? rec.preds[m] : rec.preds[cfg][m];
        const predTxt = p.pred === 1 ? 'Lenfödem (1)' : 'Sağlam (0)';
        const ok = p.pred === rec.label;
        const badge = ok ? '<span class="badge-ok">✅ Doğru</span>' : '<span class="badge-err">❌ Hatalı</span>';
        html += `
          <div class="model-card">
            <h3>${{p.display}}</h3>
            <img src="${{p.cam}}" onclick="openZoom(this.src)" />
            <div style="margin-top:8px;font-size:0.9rem;">Tahmin: <strong>${{predTxt}}</strong> ${{badge}}</div>
            <div class="metrics-row">
              <div><div class="m-val">${{p.prob_raw.toFixed(3)}}</div><div class="m-lbl">Ham Olasılık</div></div>
              <div><div class="m-val" style="color:var(--green)">${{p.prob_cal.toFixed(3)}}</div><div class="m-lbl">Kalibreli (T=${{p.temperature.toFixed(2)}})</div></div>
            </div>
            <div style="color:#8b949e;font-size:0.78rem;margin-top:6px;">Katman ${{p.fold}} Held-Out Test</div>
          </div>`;
      }});
      document.getElementById('cardsGrid').innerHTML = html;
    }}

    function renderDataset() {{
      const q = document.getElementById('dsSearch').value.toLowerCase();
      const rows = DATA.dataset.filter(r =>
        r.id.toLowerCase().includes(q) || r.pmcid.toLowerCase().includes(q) ||
        r.note.toLowerCase().includes(q) || r.extremity.toLowerCase().includes(q)
      );
      document.getElementById('dsBody').innerHTML = rows.map(r => `
        <tr>
          <td><strong>${{r.id}}</strong></td>
          <td>${{r.label === 1 ? '🔴 Lenfödem (1)' : '🟢 Sağlam (0)'}}</td>
          <td>${{r.extremity}}</td>
          <td><a href="https://pmc.ncbi.nlm.nih.gov/articles/${{r.pmcid}}/" target="_blank" style="color:var(--accent)">${{r.pmcid}}</a></td>
          <td>${{r.license}}</td>
          <td style="white-space:normal;min-width:280px;">${{r.note}}</td>
        </tr>`).join('');
    }}

    populateScans();
    renderDataset();
  </script>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built GitHub Pages site in {out_dir.resolve()} ({len(showcase_records)} showcase scans).")


if __name__ == "__main__":
    main()
