# Ç1 — Literatür Özeti ve Karşılaştırmalı İnceleme

**Proje Başlığı:** Sınırlı ve Dengesiz Lenfosintigrafi Veri Setlerinde Derin Öğrenme ile Lenfödem Tespiti, Sağlamlık Analizi ve Başarım Değerlendirmesi  
**Öğrenci:** Ömer KAYA (23040301022 — Yazılım Mühendisliği)  
**Üniversite:** İstanbul Topkapı Üniversitesi, Mühendislik ve Doğa Bilimleri Fakültesi  

---

## 1. Lenfödem ve Lenfosintigrafi Görüntüleme

Lenfödem, lenfatik sistemin doğumsal (primer) ya da cerrahi, radyoterapi, travma ve enfeksiyon kaynaklı (sekonder) yetersizliği sonucu interstisyel alanda protein açısından zengin sıvının birikmesiyle gelişen kronik ve ilerleyici bir hastalıktır. Klinik tanıda altın standart nükleer tıp görüntüleme yöntemi olan **lenfosintigrafi**, ekstremitenin distal bölgesine (el veya ayak parmak arasına) $^{99\text{m}}\text{Tc}$ işaretli radyokolloid enjekte edilmesinin ardından gama kamera ile erken ve geç fazda lenfatik drenajın izlenmesine dayanır.

Lenfosintigrafi taramalarında patolojik lenfödem tanısını destekleyen başlıca görsel bulgular şunlardır:
1. **Lenf akışı gecikmesi veya yokluğu:** Ana toplayıcı lenfatik kanalların görünmemesi ya da asimetrik olarak zayıf seçilmesi.
2. **Bölgesel lenf nodu tutulum eksikliği:** Alt ekstremitede inguinal/iliyak, üst ekstremitede aksiller lenf düğümlerinde radyofarmasötik birikiminin azalması veya tamamen kaybolması.
3. **Dermal geri akış (*dermal backflow*):** Radyoaktif maddenin derin toplayıcı damarlardan cilt altı yüzeyel lenfatik ağa sızarak ekstremite boyunca yaygın, sisli ve yoğun tutulum oluşturması.
4. **Kollateral drenaj ve popliteal/epitroklear nod tutulumu:** Tıkanıklık nedeniyle alternatif derin lenfatik yolların devreye girmesi.

Buna karşın lenfosintigrafi görüntüleri doğal görüntülere kıyasla düşük uzamsal çözünürlüğe, yüksek Poisson sayım gürültüsüne ve çekim protokolleri arasında belirgin kontrast farklılıklarına sahiptir. Ayrıca nadir ve hassas bir nükleer tıp modalitesi olması nedeniyle literatürde halka açık, geniş ölçekli ve etiketli lenfosintigrafi veri seti neredeyse hiç bulunmamaktadır.

---

## 2. Sınırlı Tıbbi Görüntü Verilerinde Transfer Öğrenme

Derin evrişimli sinir ağları (CNN) milyonlarca parametre içerdiğinden, birkaç düzine tıbbi görüntü üzerinde sıfırdan eğitildiklerinde eğitim verisini ezberleyerek aşırı öğrenme (*overfitting*) yaşamaktadır.

- **Tajbakhsh ve ark. (2016)**, dört farklı tıbbi görüntüleme modalitesinde (radyoloji, kardiyoloji, gastroenteroloji) sıfırdan eğitilen derin ağlar ile doğal görüntüler (ImageNet) üzerinde ön eğitimli modellerin aşamalı ince ayarını (*layer-wise fine-tuning*) sistematik olarak kıyaslamıştır. Çalışma, özellikle eğitim örneklerinin çok kısıtlı olduğu senaryolarda ön eğitimli ağların hem daha yüksek genelleme başarımı sunduğunu hem de eğitim kümesi boyutundaki azalmaya karşı çok daha dayanıklı olduğunu kanıtlamıştır.
- Modern mimari ailesinde **ResNet50** (He ve ark., 2016) artık bağlantılarla derin özellik çıkarımı sağlarken, **DenseNet121** (Huang ve ark., 2017) katmanlar arası yoğun özellik yeniden kullanımı sayesinde daha az parametreyle (`6,96M`) sınırlı veride güçlü temsil kapasitesi sunar; **EfficientNetB0** (Tan ve Le, 2019) ise bileşik ölçekleme (*compound scaling*) ile en düşük parametre (`4,01M`) ve hesaplama maliyetinde yüksek ayırt edicilik hedefler.

---

## 3. Evrişimli Ağlarda Sınıf Dengesizliği ve Değerlendirme Yanılgısı

Klinik nükleer tıp arşivlerinde hastalık şüphesiyle çekilen tetkikler çoğunlukta olduğundan, gerçekçi veri setleri sıklıkla şiddetli sınıf dengesizliği sergiler.

- **Buda, Maki ve Mazurowski (2018)**, evrişimli sinir ağlarında sınıf dengesizliğinin sınıflandırma performansı üzerindeki etkisini farklı dengesizlik oranları altında kapsamlı biçimde incelemiştir. Sonuçlar, standart çapraz entropi kaybının çoğunluk sınıfı lehine karar sınırını kaydırdığını ve özellikle küçük veri rejiminde azınlık sınıfının tamamen baskılanabildiğini göstermiştir.
- **Doğruluk (*Accuracy*) Paradoksu:** 50 lenfödemli ve 10 sağlam görüntüden oluşan 5:1 oranlı bir veri setinde, bütün görüntülere körü körüne "lenfödemli" etiketi atayan sabit bir temel model dahi **%83,3 doğruluk** ve **0,909 F1 skoru** üretir; ancak sağlam vakaları ayırt etme oranı (**Specificity / Özgüllük**) **%0,0** düzeyindedir. Bu nedenle sınırlı ve dengesiz tıbbi çalışmalarda yalnızca doğruluk yerine **Specificity**, **Balanced Accuracy**, **ROC-AUC**, **MCC** ve belirsizlik aralıklarının (**bootstrap %95 güven aralıkları**) raporlanması zorunludur.
- Dengesizliğe karşı eğitim aşamasında **sınıf ağırlıklandırma (*Class Weighting*)** azınlık sınıfı hatalarına daha yüksek ceza uygular; **kontrollü veri artırma (*Controlled Data Augmentation*)** ise anatomik anlamı bozmadan (aşırı kırpma veya yapay distorsiyon yapmadan) örnek çeşitliliğini artırarak genelleme kararlılığını destekler.

---

## 4. Lenfödem Tespitinde Derin Öğrenme Çalışmaları ve Literatür Boşluğu

Lenfödem üzerine yayımlanan güncel yapay zekâ çalışmaları incelendiğinde, araştırmaların büyük ölçüde klinik fotoğraflar veya kesitsel tomografi (BT) görüntülerine odaklandığı görülmektedir:

| Çalışma | Kullanılan Modalite | Görev / Odak | Kalibrasyon (ECE/Brier) | Açıklanabilirlik (Grad-CAM) | Lenfosintigrafi Odaklı mı? |
|---|---|---|---|---|---|
| **Tajbakhsh ve ark. (2016)** | BT, Ultrason, Endoskopi | Transfer öğrenme vs. sıfırdan eğitim | Yok | Yok | Hayır |
| **Buda ve ark. (2018)** | Çeşitli görüntü veri setleri | CNN'lerde sınıf dengesizliği analizi | Yok | Yok | Hayır |
| **Son ve ark. / Sci. Rep. (2022)** | Bilgisayarlı Tomografi (BT) | Lenfödem kaynaklı fibrozis nicel tahmini | Yok | Sınırlı | Hayır |
| **Pelvik BT Tarama Çalışması (2023)** | Pelvik BT | Lenfödem risk/tarama sınıflandırması | Yok | Yok | Hayır |
| **Alt Ekstremite Ödem (Sci. Rep., 2025)** | Klinik Fotoğraflar (RGB) | Ödem hastalıklarının sınıflandırılması | Yok | Var | Hayır |
| **Guo ve ark. (2017)** | Doğal görüntü kıyaslamaları | Aşırı özgüven analizi & Temperature Scaling | Var (ECE, NLL) | Yok | Hayır |
| **Selvaraju ve ark. (2017)** | Doğal görüntü kıyaslamaları | Grad-CAM görsel karar gerekçelendirme | Yok | Var | Hayır |
| **Bu Çalışma (2026–2027)** | **Planar Lenfosintigrafi (60 görüntü, 50:10)** | **3 CNN mimarisi + 4 dengesizlik ayarı + belirsizlik GA** | **Var (Cross-fit TS, ECE, Brier)** | **Var (TP/TN/FP/FN Grad-CAM)** | **Evet** |

Bu karşılaştırma, doğrudan **lenfosintigrafi** modalitesinde küçük ve dengesiz veri altında **azınlık sınıfı özgüllüğünü**, **olasılık kalibrasyonunu** ve **Grad-CAM açıklanabilirliğini** aynı tekrarlanabilir deney hattında ve bootstrap güven aralıklarıyla ölçen bütüncül bir değerlendirme çerçevesinin eksikliğini ortaya koymaktadır.

---

## 5. Olasılık Kalibrasyonu ve Açıklanabilirlik

- **Olasılık Kalibrasyonu (Guo ve ark., 2017):** Modern derin sinir ağları yüksek sınıflandırma doğruluğuna ulaşsalar dahi ürettikleri softmax olasılıkları gerçek hata oranlarıyla uyuşmamakta, özellikle yanlış tahminlerde aşırı yüksek güven skoru (*overconfidence*) üretmektedir. Klinik karar destek sistemlerinde yanlış bir tahminin `%98` güvenle sunulması ciddi güvenlik riski doğurur. Guo ve ark. (2017), ağ ağırlıklarını değiştirmeden ve sınıf sıralamasını (ROC-AUC) bozmadan logitleri tek bir skaler sıcaklık parametresine ($T > 0$) bölen **Temperature Scaling** yönteminin en basit ve en etkili kalibrasyon tekniği olduğunu göstermiştir. Kalibrasyon kalitesi **ECE (Expected Calibration Error)**, **Brier Score** ve **Güvenilirlik Diyagramları (*Reliability Diagrams*)** ile ölçülür.
- **Görsel Açıklanabilirlik (Selvaraju ve ark., 2017):** **Grad-CAM (*Gradient-weighted Class Activation Mapping*)**, hedef sınıf skorunun son evrişim katmanı aktivasyon haritalarına göre gradyanlarını kullanarak karar üzerinde en etkili uzamsal bölgeleri ısı haritası olarak vurgular. Sınırlı literatür veya klinik görüntülerde Grad-CAM yalnızca patolojik odaklanmayı doğrulamakla kalmaz, aynı zamanda modelin arka plan artefaktları veya çerçeve çizgileri gibi **kestirme (*shortcut*)** ipuçlarına dayanıp dayanmadığını ortaya çıkarır.

---

## 6. Öne Çıkan Temel Kaynaklar

1. Tajbakhsh, N., Shin, J. Y., Gurudu, S. R., Hurst, R. T., Kendall, C. B., Gotway, M. B., & Liang, J. (2016). Convolutional neural networks for medical image analysis: Full training or fine tuning? *IEEE Transactions on Medical Imaging*, 35(5), 1299–1312.
2. Buda, M., Maki, A., & Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. *Neural Networks*, 106, 249–259.
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 1321–1330.
4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
6. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4700–4708.
7. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*, 6105–6114.
8. Demner-Fushman, D., Antani, S., Simpson, M., & Thoma, G. R. (2012). Design and development of a multimodal biomedical information retrieval system (Open-i, U.S. National Library of Medicine). *Journal of Computing Science and Engineering*, 6(2), 168–177.
