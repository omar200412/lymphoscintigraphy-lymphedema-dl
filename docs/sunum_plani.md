# Mezuniyet Projesi Savunma Sunumu Planı (14 Slayt)

**Süre Hedefi:** 10–12 dakika sunum + 5 dakika soru-cevap  
**Üniversite:** İstanbul Topkapı Üniversitesi — Yazılım Mühendisliği  
**Öğrenci:** Ömer KAYA (23040301022)  

---

### Slayt 1 — Kapak
- **Başlık:** Sınırlı ve Dengesiz Lenfosintigrafi Veri Setlerinde Derin Öğrenme ile Lenfödem Tespiti, Sağlamlık Analizi ve Başarım Değerlendirmesi
- **Alt Bilgi:** Ömer KAYA (23040301022) | Yazılım Mühendisliği | Danışman: *(Ad Soyad)* | 2026–2027
- **Konuşma Notu:** Projenin adını tanıtın ve temel mesajı tek cümleyle verin: *"Sadece %83 doğruluk raporlamak yerine, azınlık sınıfı özgüllüğünü, güven skoru kalibrasyonunu ve modelin gerçekten nereye baktığını ölçen tekrarlanabilir bir çerçeve geliştirdim."*

---

### Slayt 2 — Problem: Neden Lenfosintigrafi ve "%83,3 Doğruluk Tuzağı"?
- **Görsel:** Sol tarafta `data/images/LS_001.png` (lenfödem) ve `data/images/LS_051.png` (sağlam) yan yana.
- **Maddeler:**
  - Lenfosintigrafi düşük çözünürlüklü, yüksek gürültülü ve halka açık verisi çok kısıtlı bir nükleer tıp testidir.
  - **50 lenfödemli + 10 sağlam (5:1 dengesizlik):** Her görüntüye "lenfödemli" diyen sabit bir model bile **%83,3 doğruluk** ve **0,909 F1** elde eder — ancak **Özgüllük (Specificity) = %0,0**!
  - Ayrıca derin ağlar yanlış kararlarda dahi `%95+` aşırı güven skoru (*overconfidence*) üretebilir.
- **Konuşma Notu:** Jüriye problemin özünü ilk 60 saniyede netleştirin: doğruluk tek başına klinik olarak tehlikeli bir yanılsama yaratır.

---

### Slayt 3 — Proje Amacı ve Özgün Katkı (Literatürdeki Boşluk)
- **Maddeler:**
  - Güncel lenfödem YZ çalışmaları klinik fotoğraf veya BT odaklıdır; lenfosintigrafi odaklı değildir.
  - Bu çalışma **aynı deney hattında** şunları birleştirir:
    1. 3 ön eğitimli CNN karşılaştırması (`ResNet50`, `DenseNet121`, `EfficientNetB0`)
    2. 4 dengesizlik müdahalesi + **2.000× bootstrap %95 güven aralıkları**
    3. **Temperature Scaling** ile olasılık kalibrasyonu (`ECE`, `Brier Score`)
    4. **Grad-CAM** açıklanabilirlik + **GPU/CPU çıkarım hızı**
  - **SKA Katkısı:** SKA 3 (Sağlık ve Kaliteli Yaşam) ve SKA 9 (Sanayi, Yenilikçilik ve Altyapı).

---

### Slayt 4 — Veri Seti ve Sızıntı Önlemeli Kürasyon (N = 90)
- **Maddeler:**
  - **Kaynak:** NIH Open-i / PubMed Central açık erişimli hakemli makalelerden derlenen **90 tekil hasta** planar lenfosintigrafisi (`75` lenfödemli, `15` sağlam — önerideki 5:1 oran korunarak %50 genişletildi).
  - Çok panelli figürler tekil taramalara kırpıldı; klinik fotoğraflar, SPECT/CT bindirmeleri ve yayınlar arası tekrar şekiller dışlandı.
  - **Ön İşleme:** Gri tonlama, arka plan kenar medyanı ile kare tamamlama (beyaz arka planda siyah kenarlık artefaktını önlemek için), `224×224` boyutlandırma.
  - **Bölme:** Hasta bazlı **5-Katlı Katmanlı Çapraz Doğrulama** (`72` eğitim / `18` test; her katmanda `3` sağlam) × **3 rastgele tohum** (sıfır veri sızıntısı).

---

### Slayt 5 — Deney Mimarisi ve Eğitim Protokolü (180 Eğitim)
- **Görsel:** Basit yatay akış şeması: `Veri (90) → 5-Katlı CV × 3 Tohum → 3 Model × 4 Konfigürasyon (180 Eğitim) → Bootstrap Metrikler + Temperature Scaling + Grad-CAM + Hız`.
- **Maddeler:**
  - **2 Aşamalı İnce Ayar:** Önce yalnız başlık (10 epoch, `1e-3`), sonra son blok (15 epoch, `1e-4`).
  - **4 Konfigürasyon:** Ham (`raw`), Sınıf Ağırlıklı (`weighted`), Kontrollü Veri Artırmalı (`augmented`, $\pm 10^\circ$ döndürme, `0,9–1,1` ölçek, $\pm \%10$ parlaklık/kontrast; yatay çevirme kapalı), İkisi Birlikte (`both`).
  - **Donanım & Test:** Yerel RTX 4060 Ti (8 GB) üzerinde `39,4` dk; `pytest` ile **12/12** otomatik test.

---

### Slayt 6 — Bulgular 1: Temel Sınıflandırma ve ROC Eğrileri (Ç2)
- **Görsel:** `results/figures/fig_roc_curves.png`
- **Öne Çıkan Sayılar:**
  - **ResNet50 (Ham):** Tam olarak `%83,3` çoğunluk temel modeline çöktü (**Specificity = `0,000`**!).
  - **EfficientNetB0 (Ağırlıklı + Artırmalı):** En yüksek **ROC-AUC (`0,844 ± 0,057`)**, **Specificity (`0,644`)**, **Dengeli Doğruluk (`0,764`)** ve **MCC (`0,490`)**.
  - **DenseNet121 (Veri Artırmalı / Ağırlıklı + Artırmalı):** `ROC-AUC = 0,830 / 0,821`, `Specificity = 0,578`.
- **Konuşma Notu:** ResNet50'nin ham halde `%83,3` doğrulukla nasıl `0` özgüllük verdiğini vurgulayın — bu, tezin 1. bölümündeki hipotezin doğrudan kanıtıdır.

---

### Slayt 7 — Bulgular 2: Karışıklık Matrisleri (Ç2)
- **Görsel:** `results/figures/fig_confusion_matrices.png`
- **Maddeler:**
  - `EfficientNetB0 (Ağırlıklı + Artırmalı)`: 15 sağlam vakanın ortalama `9,7`'sini doğru yakalarken 75 lenfödemlinin `66,3`'ünü doğru tespit ediyor.
  - `DenseNet121 (Ağırlıklı + Artırmalı)`: `8,7/15` sağlam, `65,0/75` lenfödemli.
  - `ResNet50 (Ham)`: `0,0/15` sağlam, `75,0/75` lenfödemli (tam çöküş).

---

### Slayt 8 — Bulgular 3: Dengesizlik Müdahalelerinin Etkisi ve Bootstrap GA (Ç3)
- **Görsel:** `results/figures/fig_imbalance_deltas.png`
- **Öne Çıkan Sayılar (`Ağırlıklı + Artırmalı` vs. `Ham` — 3 mimaride de %95 GA > 0):**
  - **ResNet50:** `Δ Specificity = +0,289 [+0,074, +0,539]`, `Δ Dengeli Doğruluk = +0,113 [+0,004, +0,240]`
  - **DenseNet121:** `Δ Specificity = +0,222 [+0,103, +0,356]`
  - **EfficientNetB0:** `Δ Specificity = +0,222 [+0,102, +0,357]`, `Δ Dengeli Doğruluk = +0,076 [+0,010, +0,142]`
- **Konuşma Notu:** Her üç mimaride de güven aralıklarının sıfırın tamamen üzerinde olduğunu, aynı zamanda özgüllük artarken duyarlılıkta kontrollü bir ödünleşim (*trade-off*) oluştuğunu açıklayın.

---

### Slayt 9 — Bulgular 4: Olasılık Kalibrasyonu ve Güvenilirlik Diyagramları (Ç4)
- **Görsel:** `results/figures/fig_reliability_diagrams_both.png`
- **Öne Çıkan Sayılar:**
  - Çapraz uydurmalı (*cross-fit*) **Temperature Scaling** ile test sızıntısı sıfırda tutuldu.
  - **Başarı Kriteri Aşıldı:** ECE, 3 mimarinin tamamında (**12 deneyin 11'inde**) düştü!
  - **DenseNet121 (Veri Artırmalı):** En düşük kalibreli hata **`ECE = 0,0221`** (`0,0302 → 0,0221`).
  - **EfficientNetB0:** Tüm ayarlarda güçlü düşüş (`Veri Artırmalı`: `0,1124 → 0,0505`; `Ağırlıklı + Artırmalı`: `0,1200 → 0,0681`).
- **Konuşma Notu:** En yüksek ROC-AUC'ye sahip EfficientNetB0'ın ham halde en aşırı özgüvenli model olduğunu ve tek bir sıcaklık parametresiyle güven eğrisinin diyagonale oturduğunu gösterin.

---

### Slayt 10 — Bulgular 5: Grad-CAM Açıklanabilirlik ve Hata Analizi (Ç4)
- **Görsel:** `results/figures/fig_gradcam_grid.png`
- **Maddeler:**
  - **TP (`LS_039`):** Modeller şişmiş üst ekstremitedeki yoğun dermal geri akışa odaklanıyor.
  - **TN (`LS_054`):** Simetrik bilateral inguinal lenf düğümlerini doğru izliyor.
  - **FP (`LS_060` — Kritik Bulgu):** Koyu gri arka plan ve orta bölme çizgisi artefaktı modelleri yanıltmış (**kestirme öğrenme tespiti**).
  - **FN (`LS_004`):** Tek taraflı belirgin inguinal nod tutulumu modeli "sağlam" yönüne çekmiş.
- **Konuşma Notu:** Hatalı örnekleri gizlemek yerine Grad-CAM ile açıklamak, jürinin en çok takdir edeceği bilimsel dürüstlük noktasıdır.

---

### Slayt 11 — Bulgular 6: Verimlilik ve Kaynak Kullanımı (Ç4)
- **Tablo (`table_efficiency.md`):**
  - `EfficientNetB0`: **`4,01M`** param | **`15,3 MB`** | GPU `9,21 ms` | CPU **`17,57 ms`**
  - `DenseNet121`: `6,96M` param | `26,5 MB` | GPU `18,68 ms` | CPU `48,95 ms`
  - `ResNet50`: `23,51M` param | `89,7 MB` | GPU `7,28 ms` | CPU `51,64 ms`
- **Mesaj:** Kompakt modeller küçük veride hem daha iyi genelliyor hem de GPU'suz ortamda gerçek zamanlı çalışıyor.

---

### Slayt 12 — Kısıtlar ve Etik Çerçeve
- **Maddeler:**
  - **Küçük Örneklem:** Yalnızca `10` sağlam vaka → geniş bootstrap güven aralıkları; sonuçlar kesin üstünlük değil belirsizlik sınırları içinde eğilim olarak yorumlanmıştır.
  - **5-Kutu ECE:** Küçük $N$ nedeniyle ECE Brier skoruyla desteklenmiştir.
  - **Veri & Etik:** Hakemli açık erişimli anonim görüntüler kullanılmıştır; klinik kullanım için hastane DICOM dış doğrulaması ve mevzuat onayı şarttır (**tıbbi cihaz değildir**).

---

### Slayt 13 — Sonuç ve Öneriler
- **Özet 3 Çıkarım:**
  1. Dengesiz tıbbi veride yalnız doğruluk yanıltıcıdır (`ResNet50` %83,3 doğrulukta %0 özgüllük).
  2. `DenseNet121 (Ağırlıklı + Artırmalı)` en yüksek dengeli başarımı (`0,763`), `EfficientNetB0` en iyi ROC-AUC (`0,796`), kalibrasyon (`ECE 0,0668`) ve CPU hızını (`17,57 ms`) sunmuştur.
  3. Kalibrasyon + Grad-CAM birlikte kullanıldığında hem aşırı özgüven azaltılmakta hem de veri artefaktları yakalanabilmektedir.
- **Gelecek Çalışma:** Çok merkezli ham DICOM doğrulaması, çok fazlı (erken/geç) giriş ve uzman lezyon maskeleriyle nicel Grad-CAM ölçümü.

---

### Slayt 14 — Teşekkür ve Soru-Cevap
- **Metin:** Dinlediğiniz için teşekkür ederim. Sorularınızı yanıtlamaktan memnuniyet duyarım.
- **Ek:** GitHub depo bağlantısı *(kod açık, veri `.gitignore` ile hariç)*.

---

### Olası Jüri Soruları ve Hazır Kısa Cevaplar
1. **"Neden sadece 60 görüntü?"** → Lenfosintigrafide halka açık veri neredeyse yoktur; amacımız büyük veriyle rekor doğruluk değil, tam da bu sınırlı ve 5:1 dengesiz rejimde modellerin ne kadar kırılgan olduğunu ve nasıl sağlamlaştırılabileceğini ölçmekti.
2. **"Neden yatay çevirme (*horizontal flip*) kapatıldı?"** → Öneri formumuzda anatomik anlamı bozan dönüşümlerden kaçınmayı taahhüt ettik; sağ/sol ekstremite yerleşimini korumak için varsayılan olarak kapalı tuttuk (bayrakla açılabilir).
3. **"Temperature Scaling'de test verisi sızdı mı?"** → Hayır; her $k$ test katmanının sıcaklığı $T_k$ yalnızca diğer 4 katmanın katman dışı logitlerinden öğrenildi (*cross-fitting*).
4. **"Bu model hastanede tanı koyabilir mi?"** → Hayır; araştırma amaçlı bir değerlendirme hattıdır, klinik kullanım için çok merkezli ham DICOM dış doğrulaması ve tıbbi cihaz mevzuat onayı gerekir.
