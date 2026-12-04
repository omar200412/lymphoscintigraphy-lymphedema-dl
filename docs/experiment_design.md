# Ç1 — Literatür Özeti, Veri Kaynağı/Etik Çerçeve ve Deney Tasarımı Dokümanı

**Proje Başlığı:** Sınırlı ve Dengesiz Lenfosintigrafi Veri Setlerinde Derin Öğrenme ile Lenfödem Tespiti, Sağlamlık Analizi ve Başarım Değerlendirmesi  
**Öğrenci:** Ömer KAYA (23040301022 — Yazılım Mühendisliği)  
**Üniversite:** İstanbul Topkapı Üniversitesi, Mühendislik ve Doğa Bilimleri Fakültesi

---

## 1. Kısa Literatür Özeti ve Motivasyon
- **Sınırlı Tıbbi Veride Transfer Öğrenme:** Tajbakhsh ve ark. (2016), sınırlı etiketli tıbbi görüntüleme veri setlerinde sıfırdan eğitim yerine ImageNet ön eğitimli evrişimli sinir ağlarının aşamalı ince ayarının (fine-tuning) aşırı öğrenmeyi belirgin biçimde azalttığını göstermiştir.
- **Sınıf Dengesizliği:** Buda ve ark. (2018), dengesiz sınıflandırma problemlerinde çoğunluk sınıfının kayıp fonksiyonunu domine ettiğini ve azınlık sınıfı özgüllüğünün (Specificity) çökebildiğini ortaya koymuştur. 50 lenfödemli ve 10 sağlam görüntüden oluşan veri setimizde tüm örneklere "lenfödemli" diyen sabit bir model dahi **%83,3 doğruluk (Accuracy)** elde etmekte, ancak sağlam bireylerde **%0,0 özgüllük (Specificity)** üretmektedir.
- **Olasılık Kalibrasyonu:** Guo ve ark. (2017), modern derin ağların özellikle hatalı kararlarda aşırı yüksek güven skoru (overconfidence) ürettiğini ve tek parametreli **Temperature Scaling** yönteminin sınıflandırma sıralamasını bozmadan olasılık kalibrasyonunu (ECE ve Brier skoru) iyileştirdiğini göstermiştir.
- **Açıklanabilirlik:** Selvaraju ve ark. (2017) tarafından önerilen **Grad-CAM**, son evrişim katmanındaki aktivasyon haritalarını gradyan ağırlıklarıyla birleştirerek modelin ekstremitedeki lenfatik hatlara, lenf nodu tutulumuna ve dermal geri akış (dermal backflow) bölgelerine odaklanıp odaklanmadığını görselleştirir.

---

## 2. Veri Kaynağı, Açık Erişim Lisansı ve Etik / KVKK Uyumu
- **Veri Kaynağı:** Çalışmada kullanılan 60 adet gerçek lenfosintigrafi görüntüsü (50 lenfödemli hasta, 10 sağlam kontrol), ABD Ulusal Tıp Kütüphanesi **NIH Open-i / PubMed Central** açık erişimli hakemli nükleer tıp ve lenfoloji yayınlarından derlenmiş ve görsel olarak doğrulanmıştır.
- **Anonimlik ve Gizlilik:** Tüm görüntüler hakemli açık erişim literatürde yayımlanmış, hasta kimlik bilgilerinden arındırılmış (anonimleştirilmiş) gama kamera lenfosintigrafi taramalarıdır. Klinik hastane PACS verisi kullanılmadığından kişisel sağlık verisi ihlali söz konusu değildir; buna rağmen `.gitignore` yapılandırması ile `data/` ve `results/` dizinlerinin sürüm kontrol sistemine yüklenmesi teknik olarak engellenmiştir.
- **Klinik Sorumluluk Sınırı:** Geliştirilen yazılım yalnızca akademik araştırma amaçlıdır; tıbbi cihaz niteliği taşımaz ve klinik tanı amacıyla kullanılamaz.

---

## 3. Veri Ön İşleme ve Katmanlı Bölme Stratejisi
1. **Ön İşleme:** Görüntüler gri tonlamalı yoğunluk uzayına dönüştürülür (renkli ok/ısı haritası yanlılığını önlemek için), ekstremite anatomik en-boy oranını koruyacak şekilde kenar medyan değeri ile kareye tamamlanır (`pad-to-square`), `224×224` çözünürlüğe yeniden boyutlandırılır, 3 kanala çoğaltılır ve ImageNet ortalama/standart sapma değerleriyle normalize edilir. Hem PNG/JPG hem de DICOM (`.dcm`) formatları desteklenmektedir.
2. **Sızıntı Önlemeli Katmanlı Çapraz Doğrulama:** `StratifiedGroupKFold` (`n_splits=5`) kullanılarak her katmanda sınıf oranı korunur (~48 eğitim / ~12 test; her test katmanında 10 lenfödemli + 2 sağlam) ve aynı yayın/hastaya (`patient_id`) ait görüntüler asla hem eğitim hem test katmanında yer almaz.
3. **Tekrarlı Tohumlama:** Küçük örneklem varyansını ölçmek üzere tüm deneyler 3 farklı rastgele tohum (`seed = 0, 1, 2`) ile tekrarlanır.

---

## 4. Model Mimarileri ve Deney Matrisi (Ç2 ve Ç3)
- **Mimariler:** `ResNet50`, `DenseNet121`, `EfficientNetB0` (`timm` ImageNet ön eğitimli ağırlıklar).
- **İki Aşamalı İnce Ayar (Two-Phase Fine-Tuning):**
  - *Aşama 1 (Sınıflandırıcı Başlık):* Evrişim gövdesi dondurulur, yalnızca son tam bağlantılı katman 10 epoch (`lr = 1e-3`, AdamW) eğitilir.
  - *Aşama 2 (Üst Blok İnce Ayarı):* Yalnızca en üst evrişim bloğu + sınıflandırıcı başlık 15 epoch (`lr = 1e-4`, Cosine Annealing) eğitilir; dondurulmuş BatchNorm katmanları `eval` modunda sabitlenir.
- **4 Dengesizlik ve Sağlamlık Konfigürasyonu (Ç3):**
  1. `raw` (*Ham / Temel*): Standart çapraz entropi, veri artırma yok.
  2. `weighted` (*Sınıf Ağırlıklı*): Sınıf frekansının tersiyle orantılı ağırlıklı çapraz entropi ($w_c = N / (2 N_c)$).
  3. `augmented` (*Kontrollü Veri Artırmalı*): Yalnızca eğitim katmanında anatomiyi bozmayan $\pm 10^\circ$ döndürme, $0.9\text{--}1.1$ ölçekleme, $\%3$ öteleme ve $\pm \%10$ parlaklık/kontrast değişimi.
  4. `both` (*Ağırlıklı + Artırmalı*): Sınıf ağırlıklandırma ve kontrollü veri artırmanın birlikte uygulanması.
- **Toplam Eğitim Sayısı:** $3 \text{ mimari} \times 4 \text{ konfigürasyon} \times 3 \text{ tohum} \times 5 \text{ katman} = 180$ model eğitimi.

---

## 5. Değerlendirme Metrikleri, Kalibrasyon ve Açıklanabilirlik (Ç2, Ç3, Ç4)
- **Sınıflandırma Metrikleri:** Her tohum için birleştirilmiş katman dışı (pooled out-of-fold, $N=60$) tahminler üzerinden Accuracy, Precision, Recall (Duyarlılık), Specificity (Özgüllük), F1, ROC-AUC, Balanced Accuracy, MCC ve Karışıklık Matrisi hesaplanır; 3 tohum ortalaması $\pm$ standart sapma raporlanır.
- **Belirsizlik ve Eşleştirilmiş Bootstrap:** Azınlık sınıfı kısıtı nedeniyle metrikler ve `raw` konfigürasyonuna göre değişimler ($\Delta\text{Specificity}$, $\Delta\text{Recall}$, $\Delta\text{F1}$) 2000 tekrarlı hasta-küme duyarlı eşleştirilmiş bootstrap **%95 güven aralıklarıyla** raporlanır.
- **Kalibrasyon (Temperature Scaling):** Varsayılan `crossfit` protokolünde her $k$ test katmanı için sıcaklık parametresi $T_k > 0$, diğer 4 katmanın katman dışı logitleri üzerinde negatif log-olabilirliği (NLL) minimize edecek şekilde öğrenilir (test sızıntısı sıfırdır ve 48 görüntülük eğitim kümesi küçültülmez; alternatif iç bölme `--calib inner` bayrağıyla da desteklenir). Kalibrasyon başarısı 5 kutulu **ECE (Expected Calibration Error)**, **Brier Score** ve **Güvenilirlik Diyagramları** ile ölçülür.
- **Açıklanabilirlik ve Verimlilik:** Test katmanı modelleri üzerinden doğru ve yanlış sınıflandırılan örnekler için **Grad-CAM** ısı haritaları üretilir; ayrıca tekil görüntü çıkarım süresi (`ms/görüntü`, GPU ve CPU) ve parametre sayıları ölçülür.
