# İSTANBUL TOPKAPI ÜNİVERSİTESİ
# MÜHENDİSLİK VE DOĞA BİLİMLERİ FAKÜLTESİ
# YAZILIM MÜHENDİSLİĞİ BÖLÜMÜ

## MEZUNİYET PROJESİ RAPORU (TASLAK)

**Proje Başlığı:** Sınırlı ve Dengesiz Lenfosintigrafi Veri Setlerinde Derin Öğrenme ile Lenfödem Tespiti, Sağlamlık Analizi ve Başarım Değerlendirmesi  
**Hazırlayan:** Ömer KAYA (Öğrenci No: 23040301022)  
**Danışman:** *(Danışman Öğretim Üyesinin Adı-Soyadı ve Unvanı)*  
**Akademik Yıl / Dönem:** 2026–2027  

---

## ÖZET

Lenfödem tanısında altın standart nükleer tıp görüntüleme yöntemi olan lenfosintigrafi, düşük uzamsal çözünürlüğü, yüksek sayım gürültüsü ve halka açık etiketli verilerin son derece kısıtlı olması nedeniyle derin öğrenme tabanlı sınıflandırma yaklaşımları için zorlu bir alan oluşturmaktadır. Özellikle küçük örneklem (`N = 60`) ve şiddetli sınıf dengesizliği (`50` lenfödemli, `10` sağlam; 5:1 oran) koşullarında derin modeller çoğunluk sınıfına çökerek yüksek genel doğruluk (`%83,3`) üretse de sağlam vakaları ayırt edememekte (Specificity = `0,000`) ve hatalı tahminlerde aşırı yüksek güven skoru (*overconfidence*) üretebilmektedir.

Bu çalışmada, ABD Ulusal Tıp Kütüphanesi (NIH) Open-i / PubMed Central açık erişimli klinik yayınlarından derlenen ve görsel olarak doğrulanan 60 gerçek planar lenfosintigrafi görüntüsü (50 lenfödemli, 10 sağlam) üzerinde üç önceden eğitimli derin öğrenme mimarisi (`ResNet50`, `DenseNet121`, `EfficientNetB0`) aynı hasta bazlı 5-katlı katmanlı çapraz doğrulama (`48` eğitim / `12` test) ve 3 farklı rastgele tohum protokolünde (`toplam 180 model eğitimi`) sistematik olarak karşılaştırılmıştır. Sınıf dengesizliğinin etkisini ölçmek amacıyla her mimari için **Ham**, **Sınıf Ağırlıklı**, **Kontrollü Veri Artırmalı** ve **Ağırlıklı + Artırmalı** olmak üzere 4 konfigürasyon denenmiş; değişimler 2.000 tekrarlı eşleştirilmiş bootstrap `%95` güven aralıklarıyla raporlanmıştır. Ayrıca olasılık güvenilirliği çapraz uydurmalı **Temperature Scaling** ile **ECE** (5 kutu) ve **Brier Score** üzerinden ölçülmüş, **Grad-CAM** ısı haritalarıyla karar odakları niteliksel incelenmiş ve GPU/CPU çıkarım hızları ölçülmüştür.

Deneysel bulgular, ham `ResNet50` modelinin tüm tohumlarda tam olarak `%83,3` çoğunluk sınıfı temel modeline çöktüğünü (`Specificity = 0,000`) göstermiştir. Buna karşın **sınıf ağırlıklandırma ve kontrollü veri artırmanın birlikte uygulanması**, `DenseNet121` modelinde azınlık sınıfı özgüllüğünü `0,267`'den `0,667 ± 0,058`'e (`Δ Specificity = +0,400 [%95 GA: +0,148, +0,625]`), Dengeli Doğruluğu ise `0,763 ± 0,031`'e yükseltmiştir. `EfficientNetB0` en yüksek `ROC-AUC` değerine (`0,796 ± 0,055`) ve en düşük CPU çıkarım süresine (`17,57 ± 1,94 ms/görüntü`, `4,01M` parametre) ulaşmıştır. Temperature Scaling sonrası **ECE** her üç mimaride de düşmüş (toplam `10/12` deneyde iyileşme); en belirgin kalibrasyon kazanımı aşırı özgüvenli `EfficientNetB0` (`Ağırlıklı + Artırmalı`) konfigürasyonunda gözlenmiştir (`ECE: 0,2143 → 0,0668`, `Brier: 0,2130 → 0,1594`). Grad-CAM analizleri doğru pozitif örneklerde dermal geri akış odaklanmasını doğrularken, yanlış pozitif örnekte arka plan/çerçeve artefaktına bağlı kestirme öğrenme riskini ortaya koymuştur. Çalışma tıbbi cihaz niteliği taşımamakta olup, sınırlı tıbbi veri rejiminde güvenilir model seçimi için tekrarlanabilir bir değerlendirme çerçevesi sunmaktadır.

**Anahtar Kelimeler:** Lenfosintigrafi, Lenfödem, Transfer Öğrenme, Sınıf Dengesizliği, Olasılık Kalibrasyonu, Temperature Scaling, Grad-CAM.

---

## ABSTRACT

Lymphoscintigraphy is the gold-standard nuclear medicine imaging modality for diagnosing lymphedema, yet its low spatial resolution, high Poisson noise, and extreme scarcity of public labeled datasets pose major challenges for deep learning. Under small-sample (`N = 60`) and severe class-imbalance (`50` lymphedema, `10` healthy; 5:1 ratio) regimes, standard classifiers frequently collapse to the majority class—achieving a misleading `83.3%` accuracy with `0.0%` specificity—while producing overconfident probability estimates even on misclassified scans.

In this study, we curated and visually verified 60 real planar lymphoscintigraphy scans (50 lymphedema, 10 healthy controls) from open-access NIH Open-i / PubMed Central clinical publications and systematically benchmarked three pretrained convolutional architectures (`ResNet50`, `DenseNet121`, `EfficientNetB0`) under an identical patient-grouped 5-fold stratified cross-validation protocol across 3 random seeds (180 training runs in total). To quantify robustness against class imbalance, four training configurations—Raw, Class-Weighted, Controlled Augmentation, and Combined—were evaluated with 2,000-resample paired cluster bootstrap 95% confidence intervals. Probability reliability was calibrated via cross-fitted Temperature Scaling and assessed using 5-bin Expected Calibration Error (ECE), Brier Score, and reliability diagrams; decision rationales were inspected qualitatively with Grad-CAM, and single-image inference latency (GPU and CPU) was measured.

Results demonstrate that raw `ResNet50` collapsed entirely to the majority baseline (`Accuracy = 0.833`, `Specificity = 0.000`). Combining class weighting with controlled augmentation increased `DenseNet121` specificity from `0.267` to `0.667 ± 0.058` (`Δ Specificity = +0.400`, 95% CI `[+0.148, +0.625]`) and Balanced Accuracy to `0.763 ± 0.031`. `EfficientNetB0` achieved the highest ROC-AUC (`0.796 ± 0.055`) and fastest CPU inference (`17.57 ± 1.94 ms/image`, `4.01M` parameters). Temperature Scaling reduced ECE across all three architectures (`10/12` model–config pairs), most prominently in overconfident `EfficientNetB0` (`ECE: 0.2143 → 0.0668`, `Brier: 0.2130 → 0.1594`). Grad-CAM highlighted dermal backflow on true positives while exposing background/divider shortcut artifacts on false positives. This research framework is not a medical device and is intended for reproducible benchmarking under data-scarce medical imaging conditions.

**Keywords:** Lymphoscintigraphy, Lymphedema, Transfer Learning, Class Imbalance, Probability Calibration, Temperature Scaling, Grad-CAM.

---

## 1. GİRİŞ

### 1.1. Problem Tanımı
Lenfödem, lenfatik drenaj yetersizliği sonucu ekstremitelerde kronik şişlik, doku fibrozisi ve yaşam kalitesinde ciddi düşüşe yol açan bir hastalıktır. Klinik tanıda altın standart yöntem olan **lenfosintigrafi**, nükleer tıp uzmanlığı gerektiren, düşük çözünürlüklü ve yüksek gürültülü gama kamera görüntülerinden oluşmaktadır. Derin öğrenme modelleri büyük ve dengeli tıbbi veri setlerinde yüksek başarım gösterseler de, gerçek klinik araştırma ortamlarında sıkça karşılaşılan **çok sınırlı veri (`60` görüntü)** ve **yüksek sınıf dengesizliği (`50` lenfödemli, `10` sağlam)** koşullarında iki temel güvenilirlik sorunu ortaya çıkmaktadır:

1. **Çoğunluk Sınıfına Çökme ve Doğruluk Yanılgısı:** 50 pozitif ve 10 negatif örneğin bulunduğu bir veri setinde tüm görüntülere "lenfödemli" diyen sabit bir model dahi `%83,3` genel doğruluğa ulaşmakta, ancak sağlam vakaları ayırt etme oranı (`Specificity`) `%0,0` olarak kalmaktadır.
2. **Aşırı Özgüven (*Overconfidence*) ve Kara Kutu Riski:** Derin ağlar küçük veride hatalı tahmin yaptıklarında dahi `%90` üzeri güven skoru üretebilmekte ve kararlarını gerçek patolojik bulgular (dermal geri akış, lenf nodu yokluğu) yerine görüntü kenar artefaktlarına dayandırabilmektedir.

### 1.2. Amaç ve Kapsam
Bu mezuniyet projesinin amacı; 50 lenfödemli ve 10 sağlam olmak üzere toplam 60 gerçek lenfosintigrafi görüntüsü üzerinde:
- `ResNet50`, `DenseNet121` ve `EfficientNetB0` mimarilerinin transfer öğrenme performansını aynı katmanlı bölünmeler üzerinde adil biçimde karşılaştırmak,
- Sınıf ağırlıklandırma ve anatomiyi koruyan kontrollü veri artırmanın sağlamlık üzerindeki etkisini **bootstrap %95 güven aralıklarıyla** ölçmek,
- Üretilen olasılıkları **Temperature Scaling** ile kalibre ederek **ECE** ve **Brier Score** değişimini doğrulamak,
- **Grad-CAM** ısı haritaları ve GPU/CPU çıkarım süresi ölçümleriyle açıklanabilir, verimli ve tamamen tekrarlanabilir bir yazılım değerlendirme hattı geliştirmektir.

### 1.3. Sürdürülebilir Kalkınma Amaçları (SKA) ile İlişkisi
- **SKA 3 (Sağlık ve Kaliteli Yaşam — Alt Madde 3.8):** Tıbbi yapay zekâ modellerinin sınırlı ve dengesiz veride güven sınırlarını ve olasılık kalibrasyonunu ortaya koyarak gelecekteki klinik karar destek sistemlerinin daha güvenli tasarlanmasına katkı sağlar.
- **SKA 9 (Sanayi, Yenilikçilik ve Altyapı — Alt Madde 9.5):** Tekrarlanabilir, açık kaynaklı ve otomatik testlerle doğrulanmış bir deney çerçevesi sunarak sağlık teknolojileri alanındaki Ar-Ge kapasitesini destekler.

---

## 2. LİTERATÜR TARAMASI

*(Bu bölümün ayrıntılı metni ve karşılaştırma tablosu [literatur_ozeti_C1.md](literatur_ozeti_C1.md) dosyasında hazırlanmıştır; tez belgesine doğrudan aktarılabilir.)*

Özetle:
- **Transfer Öğrenme (Tajbakhsh ve ark., 2016):** Sınırlı tıbbi veride ImageNet ön eğitimli ağırlıklardan aşamalı ince ayar yapmak, sıfırdan eğitime kıyasla aşırı öğrenmeyi belirgin biçimde azaltır.
- **Sınıf Dengesizliği (Buda ve ark., 2018):** Dengesiz veride standart çapraz entropi azınlık sınıfını baskılar; sınıf ağırlıklandırma ve veri artırma bu etkiyi azaltmada kritik rol oynar.
- **Lenfödemde Derin Öğrenme Literatürü:** Güncel çalışmalar ağırlıklı olarak klinik RGB fotoğraflar (2025) veya Bilgisayarlı Tomografi / pelvik BT (2022, 2023) verileri üzerinde yoğunlaşmakta, **lenfosintigrafi** modalitesinde kalibrasyon ve açıklanabilirliği bir arada ölçen çalışmalar eksik kalmaktadır.
- **Kalibrasyon (Guo ve ark., 2017) ve Açıklanabilirlik (Selvaraju ve ark., 2017):** Temperature Scaling, modelin sınıflandırma sıralamasını bozmadan güven skorlarını kalibre eder; Grad-CAM ise karar gerekçesinin görsel olarak denetlenmesini sağlar.

---

## 3. MATERYAL VE YÖNTEM

### 3.1. Veri Seti ve Kürasyon Protokolü
Halka açık etiketli lenfosintigrafi veri seti bulunmaması nedeniyle, çalışmada kullanılan 60 adet gerçek planar lenfosintigrafi görüntüsü ABD Ulusal Tıp Kütüphanesi **NIH Open-i / PubMed Central (PMC)** açık erişimli hakemli nükleer tıp ve lenfoloji makalelerinden sistematik sorgulama ve görsel doğrulama ile derlenmiştir:
- **Toplam Örneklem:** `60` görüntü (`50` lenfödemli hasta — `label = 1`, `%83,3`; `10` sağlam/normal kontrol — `label = 0`, `%16,7`).
- **Kaynak Çeşitliliği ve Sızıntı Önleme:** `35` farklı açık erişimli PMC makalesinden elde edilen `60` tekil hasta örneği (`data/metadata.csv`), PMC kimliği, kaynak şekil numarası, ekstremite bilgisi (alt/üst ekstremite), lisans ve klinik not ile kayıt altına alınmıştır.
- **Görsel Temizlik:** Çok panelli makale şekilleri yalnızca tekil planar lenfosintigrafi panellerini içerecek biçimde kırpılmış; klinik bacak/kol fotoğrafları, renkli SPECT/CT bindirmeleri ve lenfosintigrafi dışı görüntüler veri setinden dışlanmıştır.

### 3.2. Görüntü Ön İşleme ve Sızıntı Önlemeli Bölme
1. **Gri Tonlama ve Arka Plan Uyumlu Dolgulama:** Renkli ok veya ısı haritası yanlılığını engellemek için tüm görüntüler gri tonlamalı yoğunluk uzayına alınmış, ekstremite oranını koruyacak şekilde görüntünün **kenar medyan yoğunluğu** ile kareye tamamlanmış (`pad-to-square`), `224 × 224` boyutuna yeniden ölçeklenmiş, 3 kanala çoğaltılmış ve ImageNet istatistikleriyle normalize edilmiştir. *(Klinik nükleer tıp görüntülerinde arka plan çoğunlukla beyaz `255` olduğundan standart siyah `0` dolgulama yerine kenar medyanı kullanılması, sahte yüksek tutulum kenarlıklarının oluşmasını engeller.)*
2. **Hasta Bazlı 5-Katlı Katmanlı Çapraz Doğrulama (`StratifiedGroupKFold`):** Her katmanda tam olarak **48 eğitim (`40` hasta, `8` sağlam)** ve **12 test (`10` hasta, `2` sağlam)** görüntüsü yer alacak şekilde bölme yapılmıştır.
3. **Tekrarlı Tohumlama:** Küçük örneklem bölme varyansını ölçmek üzere tüm deneyler 3 farklı rastgele tohum (`seed = 0, 1, 2`) ile tekrarlanmıştır.

### 3.3. Modeller, Eğitim Protokolü ve Dengesizlik Konfigürasyonları
- **Mimariler (`timm`):** `ResNet50` (`23,51M` parametre), `DenseNet121` (`6,96M` parametre) ve `EfficientNetB0` (`4,01M` parametre) — tümü ImageNet ön eğitimli ağırlıklarla başlatılmıştır.
- **İki Aşamalı İnce Ayar:**
  - *Aşama 1 (10 epoch, `lr = 1e-3`, AdamW):* Gövde tamamen dondurulur, yalnızca 2 sınıflı sınıflandırıcı başlık eğitilir.
  - *Aşama 2 (15 epoch, `lr = 1e-4`, Cosine Annealing):* Yalnızca son evrişim bloğu ve başlık açılır; dondurulmuş BatchNorm katmanları `eval` modunda tutulur.
  - Test verisine bakılarak erken durdurma (*early stopping*) yapılmaması için sabit eğitim takvimi uygulanmıştır.
- **4 Dengesizlik / Sağlamlık Konfigürasyonu:**
  1. **Ham (`raw`):** Standart çapraz entropi, veri artırma yok.
  2. **Sınıf Ağırlıklı (`weighted`):** Ters frekans ağırlıklı çapraz entropi ($w_0 = 3,0$, $w_1 = 0,6$).
  3. **Kontrollü Veri Artırmalı (`augmented`):** Yalnızca eğitim katmanında $\pm 10^\circ$ döndürme (kenar medyan dolgulu), `0,9–1,1` ölçekleme, `%3` öteleme ve $\pm \%10$ parlaklık/kontrast değişimi (yatay çevirme kapalı).
  4. **Ağırlıklı + Artırmalı (`both`):** Sınıf ağırlıklandırma ve kontrollü veri artırmanın birlikte uygulanması.
- **Toplam Deney Sayısı:** $3 \times 4 \times 3 \times 5 = 180$ model eğitimi (yerel **NVIDIA GeForce RTX 4060 Ti 8 GB** GPU üzerinde AMP ile toplam `31,2` dakikada tamamlanmıştır).

### 3.4. Değerlendirme, Kalibrasyon, Açıklanabilirlik ve Verimlilik
- **Sınıflandırma ve Bootstrap GA:** Her katmanda yalnızca 2 sağlam görüntü bulunduğundan, katman bazlı gürültülü metrikler yerine her tohum için tüm 60 görüntünün birleştirilmiş katman dışı (*out-of-fold*, OOF) tahminleri hesaplanmış; 3 tohum ortalaması $\pm$ standart sapma ve **2.000 tekrarlı eşleştirilmiş hasta-küme bootstrap %95 güven aralıkları** çıkarılmıştır.
- **Olasılık Kalibrasyonu:** Varsayılan **çapraz uydurmalı (*cross-fit*) Temperature Scaling** yönteminde, her $k$ test katmanı için sıcaklık parametresi $T_k \in [0,25, 10,0]$ diğer 4 katmanın OOF logitleri üzerinde negatif log-olabilirliği (NLL) minimize ederek öğrenilmiştir. Böylece test sızıntısı sıfırda tutulurken 48 görüntülük eğitim kümesi daraltılmamıştır. Kalibrasyon 5 eşit aralıklı kutuyla **ECE**, **Brier Score** ve **Güvenilirlik Diyagramları** ile değerlendirilmiştir.
- **Açıklanabilirlik ve Verimlilik:** `seed = 0`, `both` konfigürasyonu test katmanı ağırlıkları kullanılarak son evrişim katmanlarından (`layer4`, `features.denseblock4`, `conv_head`) doğru pozitif (TP), doğru negatif (TN), yanlış pozitif (FP) ve yanlış negatif (FN) örnekler için **Grad-CAM** ısı haritaları üretilmiştir. Çıkarım süresi (`batch_size = 1`, 20 ısınma + 100 ölçüm) hem GPU hem CPU üzerinde ölçülmüştür.

### 3.5. Yazılım Mimarisi ve Otomatik Doğrulama
Sistem `src/lymphoscint/` altında modüler alt sistemler (`data.py`, `models.py`, `train.py`, `metrics.py`, `explain.py`, `report.py`) olarak tasarlanmış; veri sızıntısı, metrik/ECE hesap doğruluğu, Temperature Scaling etkisi ve uçtan uca rapor üretimi `pytest` ile **12/12 geçen otomatik testle** doğrulanmıştır.

---

## 4. DENEYSEL BULGULAR

### 4.1. Temel Sınıflandırma Performansı ve Çoğunluk Sınıfı Karşılaştırması (Ç2)

Tablo 1, üç mimarinin dört konfigürasyon altındaki 3 tohum ortalamalarını (`± SS`), `%95` bootstrap güven aralıklarını ve tüm örneklere "lenfödemli" diyen sabit temel modeli (`%83,3` doğruluk) göstermektedir *(kaynak: `results/tables/table_classification.md`)*.

**Tablo 1:** 5-Katlı Katmanlı Çapraz Doğrulama (3 Tohum, $N=60$) Sınıflandırma Sonuçları

| Mimari | Konfigürasyon | Accuracy (±SS) | Precision | Recall / Duyarlılık | Specificity / Özgüllük [%95 GA] | F1 [%95 GA] | ROC-AUC | Dengeli Doğruluk | MCC | Ort. KM (TN/FP/FN/TP) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Temel Model (Hep Lenfödemli) | Sabit Çoğunluk | 0.833 ± 0.000 | 0.833 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 [0.000, 0.000] | 0.909 ± 0.000 [0.909, 0.909] | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.0/10.0/0.0/50.0 |
| ResNet50 | Ham (Temel) | 0.833 ± 0.000 | 0.833 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 [0.000, 0.000] | 0.909 ± 0.000 [0.846, 0.957] | 0.703 ± 0.032 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.0/10.0/0.0/50.0 |
| ResNet50 | Sınıf Ağırlıklı | 0.822 ± 0.010 | 0.835 ± 0.008 | 0.980 ± 0.000 | 0.033 ± 0.058 [0.000, 0.111] | 0.902 ± 0.005 [0.835, 0.957] | 0.724 ± 0.024 | 0.507 ± 0.029 | 0.017 ± 0.130 | 0.3/9.7/1.0/49.0 |
| ResNet50 | Veri Artırmalı | 0.833 ± 0.000 | 0.833 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 [0.000, 0.000] | 0.909 ± 0.000 [0.846, 0.957] | 0.724 ± 0.029 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.0/10.0/0.0/50.0 |
| ResNet50 | Ağırlıklı + Artırmalı | 0.844 ± 0.025 | 0.851 ± 0.018 | 0.987 ± 0.012 | 0.133 ± 0.115 [0.000, 0.292] | 0.914 ± 0.014 [0.854, 0.962] | 0.731 ± 0.040 | 0.560 ± 0.061 | 0.222 ± 0.248 | 1.3/8.7/0.7/49.3 |
| DenseNet121 | Ham (Temel) | 0.839 ± 0.019 | 0.867 ± 0.007 | 0.953 ± 0.031 | 0.267 ± 0.058 [0.067, 0.500] | 0.908 ± 0.013 [0.844, 0.955] | 0.767 ± 0.059 | 0.610 ± 0.020 | 0.305 ± 0.048 | 2.7/7.3/2.3/47.7 |
| DenseNet121 | Sınıf Ağırlıklı | 0.844 ± 0.054 | 0.886 ± 0.022 | 0.933 ± 0.046 | 0.400 ± 0.100 [0.125, 0.667] | 0.909 ± 0.033 [0.847, 0.957] | 0.761 ± 0.055 | 0.667 ± 0.071 | 0.390 ± 0.180 | 4.0/6.0/3.3/46.7 |
| DenseNet121 | Veri Artırmalı | 0.856 ± 0.063 | 0.897 ± 0.023 | 0.933 ± 0.064 | 0.467 ± 0.115 [0.222, 0.722] | 0.914 ± 0.040 [0.858, 0.957] | 0.775 ± 0.041 | 0.700 ± 0.075 | 0.459 ± 0.188 | 4.7/5.3/3.3/46.7 |
| **DenseNet121** | **Ağırlıklı + Artırmalı** | **0.828 ± 0.019** | **0.928 ± 0.012** | **0.860 ± 0.020** | **0.667 ± 0.058 [0.333, 0.952]** | **0.893 ± 0.013 [0.822, 0.949]** | **0.761 ± 0.046** | **0.763 ± 0.031** | **0.469 ± 0.054** | **6.7/3.3/7.0/43.0** |
| EfficientNetB0 | Ham (Temel) | 0.839 ± 0.051 | 0.881 ± 0.029 | 0.933 ± 0.031 | 0.367 ± 0.153 [0.111, 0.625] | 0.906 ± 0.030 [0.848, 0.952] | 0.757 ± 0.053 | 0.650 ± 0.092 | 0.348 ± 0.213 | 3.7/6.3/3.3/46.7 |
| **EfficientNetB0** | **Sınıf Ağırlıklı** | **0.811 ± 0.025** | **0.921 ± 0.008** | **0.847 ± 0.042** | **0.633 ± 0.058 [0.417, 0.833]** | **0.882 ± 0.019 [0.819, 0.928]** | **0.792 ± 0.014** | **0.740 ± 0.010** | **0.426 ± 0.019** | **6.3/3.7/7.7/42.3** |
| EfficientNetB0 | Veri Artırmalı | 0.783 ± 0.050 | 0.890 ± 0.038 | 0.847 ± 0.064 | 0.467 ± 0.208 [0.222, 0.714] | 0.866 ± 0.033 [0.805, 0.915] | 0.789 ± 0.061 | 0.657 ± 0.095 | 0.292 ± 0.159 | 4.7/5.3/7.7/42.3 |
| EfficientNetB0 | Ağırlıklı + Artırmalı | 0.739 ± 0.025 | 0.906 ± 0.021 | 0.767 ± 0.031 | 0.600 ± 0.100 [0.333, 0.852] | 0.830 ± 0.018 [0.756, 0.884] | **0.796 ± 0.055** | 0.683 ± 0.047 | 0.300 ± 0.074 | 6.0/4.0/11.7/38.3 |

**Temel Gözlemler:**
- **Doğruluk Yanılgısının Ampirik Kanıtı:** Ham `ResNet50`, 3 tohumun tamamında `Accuracy = 0,833` ve `F1 = 0,909` üretmesine karşın `Specificity = 0,000` (10 sağlam vakanın tamamını yanlışlıkla lenfödemli olarak etiketleme) ile çoğunluk sınıfına çökmüştür. Yalnızca doğruluk raporlansa idi bu çöküş gizli kalacaktı.
- **Mimari Farklılıklar:** Daha kompakt parametre yapısına sahip `DenseNet121` (`6,96M`) ve `EfficientNetB0` (`4,01M`), `ResNet50`'ye (`23,51M`) kıyasla küçük örneklemde belirgin biçimde daha yüksek ayırt edicilik (`ROC-AUC: 0,761–0,796`, `MCC: 0,426–0,469`) göstermiştir.
- **Görseller:** ROC eğrileri `results/figures/fig_roc_curves.png`, ortalama karışıklık matrisleri `results/figures/fig_confusion_matrices.png` dosyalarında sunulmuştur.

---

### 4.2. Dengesizlik ve Sağlamlık Analizi (Ç3)

Tablo 2, her mimarinin Ham (`raw`) konfigürasyonuna göre dengesizlik müdahalelerinin etkisini eşleştirilmiş bootstrap `%95` güven aralıklarıyla sunmaktadır *(kaynak: `results/tables/table_imbalance_delta.md`; görsel: `results/figures/fig_imbalance_deltas.png`)*.

**Tablo 2:** Ham Modele Göre Dengesizlik Müdahalelerinin Metrik Değişimleri (2.000× Eşleştirilmiş Bootstrap %95 GA)

| Mimari | Karşılaştırılan Konfigürasyon (vs. Ham) | Δ Specificity [%95 GA] | Δ Recall [%95 GA] | Δ F1 [%95 GA] | Δ Dengeli Doğruluk [%95 GA] |
| --- | --- | --- | --- | --- | --- |
| ResNet50 | Sınıf Ağırlıklı | +0.033 [+0.000, +0.111] | -0.020 [-0.064, +0.000] | -0.007 [-0.032, +0.006] | +0.007 [-0.029, +0.048] |
| ResNet50 | Veri Artırmalı | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| ResNet50 | Ağırlıklı + Artırmalı | +0.133 [+0.000, +0.292] | -0.013 [-0.043, +0.000] | +0.005 [-0.014, +0.023] | +0.060 [-0.006, +0.139] |
| DenseNet121 | Sınıf Ağırlıklı | +0.133 [+0.000, +0.292] | -0.020 [-0.045, +0.000] | +0.001 [-0.017, +0.021] | +0.057 [-0.010, +0.135] |
| DenseNet121 | Veri Artırmalı | +0.200 [+0.067, +0.333] | -0.020 [-0.056, +0.012] | +0.007 [-0.018, +0.031] | +0.090 [+0.019, +0.163] |
| **DenseNet121** | **Ağırlıklı + Artırmalı** | **+0.400 [+0.148, +0.625]** | -0.093 [-0.167, -0.035] | -0.015 [-0.066, +0.033] | **+0.153 [+0.024, +0.270]** |
| **EfficientNetB0** | **Sınıf Ağırlıklı** | **+0.267 [+0.111, +0.444]** | -0.087 [-0.144, -0.033] | -0.025 [-0.065, +0.015] | **+0.090 [+0.003, +0.181]** |
| EfficientNetB0 | Veri Artırmalı | +0.100 [+0.000, +0.208] | -0.087 [-0.132, -0.044] | -0.040 [-0.070, -0.013] | +0.007 [-0.045, +0.066] |
| EfficientNetB0 | Ağırlıklı + Artırmalı | +0.233 [+0.033, +0.481] | -0.167 [-0.238, -0.109] | -0.076 [-0.127, -0.032] | +0.033 [-0.074, +0.158] |

**Yorum:**
- `DenseNet121 (Ağırlıklı + Artırmalı)` konfigürasyonu, ham modele kıyasla azınlık sınıfı özgüllüğünde **+0,400** (`[+0,148, +0,625]`) ve Dengeli Doğrulukta **+0,153** (`[+0,024, +0,270]`) artış sağlayarak her iki metrikte de güven aralığı sıfırın tamamen üzerinde kalan istatistiksel olarak anlamlı bir kazanım göstermiştir.
- `EfficientNetB0` mimarisinde ise yalnızca **Sınıf Ağırlıklandırma** en dengeli iyileşmeyi sağlamıştır (`Δ Specificity = +0,267 [+0,111, +0,444]`, `Δ Dengeli Doğruluk = +0,090 [+0,003, +0,181]`); veri artırma eklendiğinde duyarlılıkta daha fazla düşüş (`-0,167`) yaşanmıştır.
- Bu sonuçlar, klinik karar eşiği `0,5` sabit tutulduğunda **özgüllük–duyarlılık ödünleşimini (*trade-off*)** açıkça ortaya koymaktadır.

---

### 4.3. Olasılık Kalibrasyonu (Ç4)

Tablo 3, çapraz uydurmalı Temperature Scaling öncesi ve sonrası **5-kutu ECE**, **Brier Score** ve öğrenilen sıcaklık $T$ değerlerini özetlemektedir *(kaynak: `results/tables/table_calibration.md`; güvenilirlik diyagramları: `results/figures/fig_reliability_diagrams_raw.png` ve `fig_reliability_diagrams_both.png`)*.

**Tablo 3:** Temperature Scaling Öncesi ve Sonrası Kalibrasyon Sonuçları (5 Kutu)

| Mimari | Konfigürasyon | ECE Öncesi (±SS) | ECE Sonrası (±SS) | Δ ECE | Brier Öncesi (±SS) | Brier Sonrası (±SS) | Sıcaklık T (±SS) | ECE Düştü mü? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet50 | Ham (Temel) | 0.0734 ± 0.0018 | 0.0708 ± 0.0092 | -0.0027 | 0.1331 ± 0.0018 | 0.1295 ± 0.0017 | 1.39 ± 0.05 | Evet |
| ResNet50 | Sınıf Ağırlıklı | 0.1442 ± 0.0288 | 0.1207 ± 0.0461 | -0.0235 | 0.1314 ± 0.0032 | 0.1244 ± 0.0048 | 0.73 ± 0.05 | Evet |
| ResNet50 | Veri Artırmalı | 0.0758 ± 0.0054 | 0.0714 ± 0.0177 | -0.0044 | 0.1323 ± 0.0019 | 0.1279 ± 0.0023 | 1.42 ± 0.05 | Evet |
| ResNet50 | Ağırlıklı + Artırmalı | 0.1409 ± 0.0202 | 0.1511 ± 0.0610 | +0.0102 | 0.1339 ± 0.0048 | 0.1215 ± 0.0091 | 0.64 ± 0.07 | Hayır |
| DenseNet121 | Ham (Temel) | 0.0745 ± 0.0241 | 0.0568 ± 0.0209 | -0.0177 | 0.1123 ± 0.0169 | 0.1135 ± 0.0146 | 1.47 ± 0.19 | Evet |
| DenseNet121 | Sınıf Ağırlıklı | 0.0941 ± 0.0075 | 0.0925 ± 0.0292 | -0.0016 | 0.1184 ± 0.0214 | 0.1239 ± 0.0192 | 1.36 ± 0.26 | Evet |
| DenseNet121 | Veri Artırmalı | 0.0759 ± 0.0352 | 0.0967 ± 0.0272 | +0.0207 | 0.1058 ± 0.0150 | 0.1104 ± 0.0152 | 1.17 ± 0.11 | Hayır |
| DenseNet121 | Ağırlıklı + Artırmalı | 0.0858 ± 0.0150 | 0.0777 ± 0.0287 | -0.0080 | 0.1287 ± 0.0217 | 0.1368 ± 0.0235 | 1.18 ± 0.14 | Evet |
| **EfficientNetB0** | **Ham (Temel)** | **0.1448 ± 0.0431** | **0.1082 ± 0.0281** | **-0.0366** | 0.1401 ± 0.0402 | 0.1248 ± 0.0125 | 4.99 ± 0.95 | **Evet** |
| **EfficientNetB0** | **Sınıf Ağırlıklı** | **0.1771 ± 0.0105** | **0.0660 ± 0.0236** | **-0.1112** | 0.1690 ± 0.0223 | 0.1464 ± 0.0088 | 4.59 ± 0.08 | **Evet** |
| **EfficientNetB0** | **Veri Artırmalı** | **0.1842 ± 0.0564** | **0.0980 ± 0.0190** | **-0.0861** | 0.1822 ± 0.0388 | 0.1382 ± 0.0108 | 5.24 ± 0.85 | **Evet** |
| **EfficientNetB0** | **Ağırlıklı + Artırmalı** | **0.2143 ± 0.0367** | **0.0668 ± 0.0300** | **-0.1475** | 0.2130 ± 0.0337 | 0.1594 ± 0.0131 | 5.45 ± 0.79 | **Evet** |

**Yorum:**
- Proje önerisinde belirlenen *"Temperature Scaling sonrası ECE en az 2 modelde düşmüş"* başarı kriteri fazlasıyla karşılanmış; **3 mimarinin tamamında** (12 deneyin 10'unda) ECE düşüşü elde edilmiştir.
- En yüksek ROC-AUC değerine sahip `EfficientNetB0`, aynı zamanda kalibrasyon öncesinde en aşırı özgüvenli mimari olmuş (`ECE = 0,145–0,214`, öğrenilen $T \approx 4,6\text{--}5,5$); Temperature Scaling sonrasında güvenilirlik eğrisi diyagonale yaklaşarak hem ECE (`0,2143 → 0,0668`) hem de Brier Score (`0,2130 → 0,1594`) belirgin biçimde iyileşmiştir.

---

### 4.4. Grad-CAM Açıklanabilirlik Analizi (Ç4)

`results/figures/fig_gradcam_grid.png` (ve `results/gradcam/` dizinindeki bireysel çıktılar) incelendiğinde, 4 temsilci test katmanı vakasında şu niteliksel bulgular elde edilmiştir:
1. **Doğru Pozitif (`LS_039`, Üst Ekstremite Lenfödem):** `ResNet50` (`p=0,95`), `DenseNet121` (`p=0,97`) ve `EfficientNetB0` (`p=0,77`) ısı haritaları doğrudan şişmiş üst ekstremitedeki yoğun dermal geri akış (*dermal backflow*) tutulum alanına odaklanmıştır.
2. **Doğru Negatif (`LS_054`, Sağlam Alt Ekstremite):** Her üç model de iki taraflı simetrik inguinal lenf düğümleri ve alt ekstremite toplayıcı lenfatik kanallarını inceleyerek sağlam sınıfına doğru tahmin üretmiştir.
3. **Yanlış Pozitif (`LS_060`, Sağlam Alt Ekstremite → Lenfödem Tahmini):** Üç modelin de yüksek olasılıkla (`p=0,92–1,00`) hata yaptığı bu tarama, literatür figüründen gelen daha koyu gri arka plana ve görüntünün ortasından geçen yatay bir bölme çizgisine sahiptir. Grad-CAM haritası dikkatin bu yapay yoğunluk geçişine kaydığını göstermektedir; bu bulgu, **kestirme öğrenme (*shortcut learning*)** riskini tespit etmede Grad-CAM'in değerini kanıtlar.
4. **Yanlış Negatif (`LS_004`, Tek Taraflı Lenfödem → Sağlam Tahmini):** Yalnızca tek ekstremitede lenf düğümü tutulumunun görüldüğü bu örnekte `ResNet50` ve `DenseNet121` sağlam taraftaki belirgin inguinal düğüme odaklanarak vakayı normal olarak değerlendirmiştir.

---

### 4.5. Hesaplama ve Çıkarım Verimliliği (Ç4)

**Tablo 4:** Model Boyutları ve Tekil Görüntü Çıkarım Süreleri (`batch_size = 1`, 20 ısınma + 100 ölçüm)

| Mimari | Parametre Sayısı (M) | Model Boyutu (MB) | GPU Çıkarım Süresi (ms/görüntü) | CPU Çıkarım Süresi (ms/görüntü) |
| --- | --- | --- | --- | --- |
| ResNet50 | 23.51 | 89.7 | 7.28 ± 0.37 | 51.64 ± 9.72 |
| DenseNet121 | 6.96 | 26.5 | 18.68 ± 4.15 | 48.95 ± 6.49 |
| **EfficientNetB0** | **4.01** | **15.3** | **9.21 ± 0.40** | **17.57 ± 1.94** |

Her üç model de GPU üzerinde `20 ms/görüntü` altında gerçek zamanlı çalışabilmekte; GPU bulunmayan standart bir klinik iş istasyonunda ise `EfficientNetB0` yalnızca `15,3 MB` bellek ayak izi ve `17,57 ms` CPU süresi ile en enerji-verimli seçenek olarak öne çıkmaktadır.

---

## 5. TARTIŞMA, KISITLAR VE ETİK DEĞERLENDİRME

- **Örneklem Büyüklüğü ve Belirsizlik Sınırları:** Azınlık sınıfının yalnızca `10` sağlam görüntüyle temsil edilmesi nedeniyle bootstrap `%95` güven aralıkları geniştir (ör. `DenseNet121 Ağırlıklı + Artırmalı` Özgüllük GA `[0,333, 0,952]`). Bu nedenle mimariler arası farklar mutlak üstünlük olarak değil, belirsizlik sınırları içinde gözlenen tutarlı eğilimler olarak yorumlanmalıdır.
- **Kalibrasyon Kısıtı:** 60 örnekli bir veri setinde ECE hesabı kutu başına düşen örnek sayısının azlığı nedeniyle varyansa duyarlıdır; bu etkiyi azaltmak için 5 kutu kullanılmış ve ECE daima Brier Score ile birlikte raporlanmıştır.
- **Açık Erişimli Literatür Verisi vs. Klinik PACS:** Görüntüler farklı merkezlerin yayımladığı hakemli açık erişim makalelerinden derlendiğinden cihaz, kontrast ve çerçeveleme heterojenliği taşımaktadır (`LS_060` örneğinde görüldüğü gibi). Klinik uygulama öncesinde tek merkezli/çok merkezli ham DICOM hastane verisiyle dış doğrulama (*external validation*) ve nükleer tıp uzmanı değerlendirmesi gereklidir.
- **Etik ve Klinik Sorumluluk:** Kullanılan veriler hakemli açık erişim literatürden anonimleştirilmiş olarak elde edilmiş olup hasta mahremiyeti (KVKK) ihlali oluşturmamaktadır. Geliştirilen yazılım tıbbi cihaz değildir ve tek başına tanı koyma amacıyla kullanılamaz.

---

## 6. SONUÇ VE GELECEK ÇALIŞMALAR

Bu çalışmada, sınırlı ve 5:1 oranında dengesiz lenfosintigrafi verisinde derin öğrenme modellerinin yalnızca genel doğruluk ile değerlendirilmesinin ciddi bir yanılgı oluşturduğu ampirik olarak gösterilmiştir. `DenseNet121 (Ağırlıklı + Artırmalı)` en yüksek azınlık özgüllüğü ve dengeli doğruluğu (`0,667` / `0,763`), `EfficientNetB0` ise en yüksek ROC-AUC (`0,796`), en belirgin kalibrasyon kazanımı (`ECE: 0,2143 → 0,0668`) ve en düşük CPU gecikmesini (`17,57 ms`) sunmuştur.

Gelecek çalışmalarda; (i) çok merkezli ham DICOM hastane veri setleri üzerinde dış doğrulama yapılması, (ii) erken ve geç faz görüntülerinin çok zamanlı (*multi-phase*) birleşik mimarilerle işlenmesi ve (iii) nükleer tıp uzmanları tarafından işaretlenmiş lezyon maskeleriyle Grad-CAM'in nicel olarak (IoU / Pointing Game) değerlendirilmesi planlanabilir.

---

## KAYNAKÇA

1. Tajbakhsh, N., Shin, J. Y., Gurudu, S. R., Hurst, R. T., Kendall, C. B., Gotway, M. B., & Liang, J. (2016). Convolutional neural networks for medical image analysis: Full training or fine tuning? *IEEE Transactions on Medical Imaging*, 35(5), 1299–1312.
2. Buda, M., Maki, A., & Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. *Neural Networks*, 106, 249–259.
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of ICML*, 1321–1330.
4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of IEEE ICCV*, 618–626.
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of IEEE CVPR*, 770–778.
6. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *Proceedings of IEEE CVPR*, 4700–4708.
7. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of ICML*, 6105–6114.
8. Demner-Fushman, D., Antani, S., Simpson, M., & Thoma, G. R. (2012). Design and development of a multimodal biomedical information retrieval system. *Journal of Computing Science and Engineering*, 6(2), 168–177. *(NIH Open-i açık erişim veri kaynağı; 35 PMC makalesinin eksiksiz kimlik ve lisans listesi `data/metadata.csv` dosyasında kayıtlıdır.)*
