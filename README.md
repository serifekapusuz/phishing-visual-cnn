# 🛡️ Görsel Benzerlik ile Sahte Giriş Sayfası (Phishing) Tespiti

**Ders:** Ağ ve Bilgi Güvenliği  
**Yöntem:** Siamese CNN (MobileNetV2 Transfer Learning + Fine-Tuning) & Kosinüs Benzerliği  
**Veri:** Canlı web sayfalarından otomatik toplanan giriş ekranı görüntüleri  

---

## 🎯 Projenin Amacı ve Çalışma Mantığı

Geleneksel oltalama (phishing) tespit yöntemleri çoğunlukla kara liste (blacklist) veya URL/HTML metin özelliklerine dayanır. Saldırganlar yeni alan adları kullanarak veya HTML kodunu karartarak (obfuscation) bu sistemleri atlatabilmektedir. Ancak kurbanı kandırabilmek için **sayfanın görsel görünümünü** hedef markaya benzetmek zorundadırlar.

Bu proje, görsel benzerlik tabanlı bir yaklaşım uygular:

1. **Ekran Görüntüsü Toplama (`src/capture.py`):** Playwright ile bilinen markaların canlı giriş sayfalarından farklı çözünürlüklerde ekran görüntüleri alınır ve gerçekçi oltalama klonu varyasyonları üretilir.
2. **Siamese CNN Özellik Çıkarımı (`src/model.py`):** ImageNet üzerinde önceden eğitilmiş `MobileNetV2` omurgasının son evrişim blokları fine-tune edilerek, her ekran görüntüsünü L2-normalize edilmiş **128 boyutlu görsel özellik vektörüne (embedding)** dönüştüren Siamese CNN eğitilir (`CosineContrastiveLoss`).
3. **Referans Marka Veritabanı (`src/train.py`):** Korunan her markanın ortalama CNN embedding vektörü ve resmi alan adları kaydedilir; ROC-AUC, Accuracy, F1, Confusion Matrix ve 2B PCA grafikleri üretilir.
4. **Phishing Karar Mekanizması (`src/detector.py`):**
   - İncelenen sayfanın görsel vektörü tüm referans markalarla **Kosinüs Benzerliği** üzerinden karşılaştırılır.
   - `Benzerlik >= Eşik` **VE** `Alan Adı != Resmi Domain` ➔ **🚨 SAHTE GİRİŞ SAYFASI (PHISHING)**
   - `Benzerlik >= Eşik` **VE** `Alan Adı == Resmi Domain` ➔ **✅ GÜVENLİ (MEŞRU)**
   - `Benzerlik < Eşik` ➔ **⚠️ BİLİNMEYEN SAYFA**

---

## 🚀 Kurulum ve Çalıştırma

Proje klasöründe sanal ortamı etkinleştirin:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Canlı URL'lerden Veri Toplama
```powershell
python -m src.capture
```

### 2. Siamese CNN Modelini Eğitme ve Değerlendirme
```powershell
python -m src.train
```

### 3. Streamlit Demo Arayüzünü Başlatma (Hocaya Sunum)
```powershell
streamlit run app.py
```

### 4. Eğitim & Analiz Notebook'unu Açma
`notebooks/training_and_evaluation.ipynb` dosyasını Jupyter veya VS Code ile açıp adım adım sunabilirsiniz.
