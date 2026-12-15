# Sıfırdan CNN ile Beyin MRI Tümör Sınıflandırması

Yapay Sinir Ağları dersi proje çalışması. Hazır eğitilmiş model kullanılmadan, PyTorch ile sıfırdan yazılmış bir CNN ile beyin MR görüntüleri 4 sınıfa ayrılır: **glioma, meningioma, tümör yok, hipofiz (pituitary)**.

**Hazırlayan:** Özge Nur Arslantürk (233405024), Bilgisayar Mühendisliği, Bolu Abant İzzet Baysal Üniversitesi

> Bu çalışma eğitim amaçlıdır, klinik kullanıma uygun değildir.

## Veri

[Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

- Training klasörü: 5600 görüntü (%85 eğitim, %15 doğrulama)
- Testing klasörü: 1600 görüntü (sınıf başına 400), yalnızca son değerlendirmede kullanıldı
- Ön işleme: 128x128 boyutlandırma, normalizasyon (ort. 0,5, std. 0,5)
- Veri artırma (yalnız eğitimde): yatay çevirme, ±10° döndürme

## Model

4 blok (Conv3x3 + BatchNorm + ReLU + MaxPool, kanallar 32-64-128-256), global ortalama havuzlama, Dropout (0,4), doğrusal çıkış katmanı (4 sınıf). Yaklaşık 0,39 milyon parametre.

Eğitim: Çapraz entropi kaybı, Adam (lr = 0,001), 15 epoch, yığın boyutu 32. Doğrulama doğruluğu en yüksek olan epoch'un ağırlıkları kaydedildi (`best_model.pth`).

## Test sonuçları (1600 görüntü)

| Metrik | Değer |
|---|---|
| Doğruluk | %79,25 |
| Makro F1 | 0,793 |
| MCC | 0,732 |

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| Glioma | 0,893 | 0,583 | 0,705 |
| Meningioma | 0,615 | 0,858 | 0,716 |
| Tümör yok | 0,908 | 0,835 | 0,870 |
| Hipofiz | 0,867 | 0,895 | 0,881 |

En büyük hata: glioma görüntülerinin 131'i meningioma olarak tahmin edildi.

![Sonuçlar](sonuclar.png)

## Çalıştırma

```bash
pip install -r requirements.txt
python app.py
```

Açılan adreste (genelde http://127.0.0.1:7860) bir MRI görüntüsü yükleyerek canlı tahmin alabilirsin.

## Dosyalar

- `model.py`: CNN mimarisi
- `app.py`: Gradio canlı demo arayüzü
- `best_model.pth`: eğitilmiş ağırlıklar
- `ProjeNotebook.ipynb`: veri hazırlama, eğitim ve metrik analizi (Colab)
- `sonuclar.png`: karışıklık matrisi ve eğitim grafiği
