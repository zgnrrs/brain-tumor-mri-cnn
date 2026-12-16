# Sıfırdan CNN ile Beyin MRI Tümör Sınıflandırması

Yapay Sinir Ağları dersi proje çalışması. Hazır eğitilmiş model kullanılmadan, PyTorch ile sıfırdan yazılmış bir CNN ile beyin MR görüntüleri 4 sınıfa ayrılır: **glioma, meningioma, tümör yok, hipofiz (pituitary)**.

**Hazırlayan:** Özge Nur Arslantürk, Bilgisayar Mühendisliği, Bolu Abant İzzet Baysal Üniversitesi

> Bu çalışma eğitim amaçlıdır, klinik kullanıma uygun değildir.

## Veri

[Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

- Training klasörü: 5600 görüntü (%85 eğitim = 4760, %15 doğrulama = 840)
- Testing klasörü: 1600 görüntü (sınıf başına 400), yalnızca son değerlendirmede kullanıldı
- Ön işleme: 128x128 boyutlandırma, normalizasyon (ort. 0,5, std. 0,5)
- Veri artırma (yalnız eğitimde): yatay çevirme, ±10° döndürme, %5'e kadar kaydırma, %90-110 yakınlaştırma, parlaklık ve kontrast (±%20) oynatma

## Model

4 blok (Conv3x3 + BatchNorm + ReLU + MaxPool, kanallar 32-64-128-256), global ortalama havuzlama, Dropout (0,4), doğrusal çıkış katmanı (4 sınıf). 390.404 parametre (yaklaşık 0,39 milyon).

## Eğitim

Çapraz entropi kaybı, AdamW (ağırlık sönümü 0,0001), OneCycle öğrenme oranı (en yüksek 0,003), 25 epoch, yığın boyutu 32. Doğrulama doğruluğu en yüksek olan epoch'un ağırlıkları kaydedildi (`best_model.pth`).

İlk denemede (Adam, sabit öğrenme oranı 0,001, 15 epoch, hafif veri artırma) test doğruluğu %79,25, makro F1 0,793 ve MCC 0,732 çıkmıştı. Doğrulama eğrisinin oynak olması üzerine eğitim tarifi değiştirildi, mimariye dokunulmadı. Değişikliklerin her birinin katkısı ayrı ayrı ölçülmedi.

## Test sonuçları (1600 görüntü)

| Metrik | Değer |
|---|---|
| Doğruluk | %91,06 (1457/1600) |
| Makro F1 | 0,9085 |
| MCC | 0,8835 |

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| Glioma | 0,9774 | 0,7575 | 0,8535 |
| Meningioma | 0,8551 | 0,9000 | 0,8770 |
| Tümör yok | 0,8869 | 1,0000 | 0,9401 |
| Hipofiz | 0,9426 | 0,9850 | 0,9633 |

143 hatanın 97'si glioma görüntülerinde: 55'i meningioma, 36'sı tümör yok, 6'sı hipofiz olarak tahmin edildi.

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
