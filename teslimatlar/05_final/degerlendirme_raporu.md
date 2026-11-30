# ADS V2 — Bileşen Bazlı Değerlendirme ve Çevrimdışı FPS Raporu

- **Donanım:** GPU `NVIDIA GeForce RTX 4060 Laptop GPU` · CPU `13th Gen Intel(R) Core(TM) i7-13700HX (x24)`
- **Zamansal şerit filtresi:** `ortalama` · **Eşleştirme IoU eşiği:** `0.5` · **Kuş bakışı yatay hata hedefi:** `≤ 20 px`

## 1. Kalibrasyon, Şerit Tespiti, Sapma ve Eğrilik Özeti

| Video / Kurulum | Kalibrasyon RMS (px) | Şerit Üretilen Oran (tam) | Etiketli Tespit Oranı | Yatay Hata (px / cm) | ΔSapma Std (cm) | Ort. Genişlik (m) | Ortanca Viraj R (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kolay_video` (1260 kare) | 0.8529 | %100.0 (ölçülen %90.6) | %100.0 (≤20px: %96.0) | 7.3 px (4.2 cm) | 0.64 | 3.73 ± 0.06 | 438 |
| `viraj_video` (1199 kare) | 0.8529 | %74.7 (ölçülen %36.0) | %75.6 (≤20px: %46.3) | 20.9 px (11.7 cm) | 0.94 | 3.76 ± 0.26 | 127 |
| `zor_video` (484 kare) | 0.8529 | %92.8 (ölçülen %65.3) | %90.0 (≤20px: %90.0) | 8.5 px (4.9 cm) | 0.60 | 3.81 ± 0.13 | 1117 |

## 2. Engel Tespiti (YOLO 6 Sınıf), Takip ve 'Kendi Şeridimizde' Doğruluğu

| Video / Kurulum | Etiketli GT | Precision (KITTI / Ham) | Recall | F1 | Kendi Şeridimizde Doğruluğu (TP / Kare) | Takip Edilen Tekil Nesne |
|---|---:|---:|---:|---:|---:|---:|
| `kolay_video` (50 kare) | 78 (TP=70, FP=0, FN=8) | %100.0 / %98.6 | %89.7 | %94.6 | %100.0 / %100.0 | 25 |
| `viraj_video` (50 kare) | 33 (TP=14, FP=0, FN=19) | %100.0 / %100.0 | %42.4 | %59.6 | %85.7 / %90.0 | 19 |
| `zor_video` (50 kare) | 129 (TP=90, FP=0, FN=39) | %100.0 / %88.2 | %69.8 | %82.2 | %100.0 / %100.0 | 55 |

## 3. Çevrimdışı İşlem Hızı (GPU ve CPU FPS — Engel + Takip Açık)

| Video / Kurulum | GPU Kararlı FPS (ms/kare) | GPU Toplam FPS | CPU Kararlı FPS (ms/kare) | CPU Ölçüm Karesi |
|---|---:|---:|---:|---:|
| `kolay_video` | **25.0 FPS** (40.0 ms) | 24.4 FPS (1260 kare) | 21.2 FPS (47.2 ms) | 100 kare |
| `viraj_video` | **23.6 FPS** (42.4 ms) | 23.6 FPS (1199 kare) | 19.7 FPS (50.8 ms) | 100 kare |
| `zor_video` | **30.1 FPS** (33.3 ms) | 30.0 FPS (484 kare) | 20.4 FPS (48.9 ms) | 100 kare |
