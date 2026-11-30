# Doğrulama Seti (`dogrulama/`)

Bu klasör, tüm test videolarında bileşen bazlı ölçüm yapmak için hazırlanan elle/görsel olarak doğrulanmış yer-gerçeği (*ground-truth*) etiketlerini içerir.

## Ortak Kare Seçim Kuralı (50 Kare / Video)

Şerit ve engel metriklerinin birebir aynı karelerde ölçülebilmesi için her videodan 0 tabanlı eşit aralıklı 50 kare seçilir:

```python
[round(i * (toplam_kare - 1) / 49) for i in range(50)]
```

## Dosya Düzeni (Çakışmasız Rol Ayrımı)

- `<kurulum_adi>_serit_etiket.json` *(Rol 2 — Şerit)*: Kuş bakışı `1280×720` koordinatlarında şerit görünürlüğü ve sol/sağ şerit noktaları (`frame_index`, `lane_visible`, `left_points`, `right_points`).
- `<kurulum_adi>_engel_etiket.json` *(Rol 3 — Engel)*: Düzeltilmiş (`undistort`) `1280×720` kamera koordinatlarında ilgili 6 COCO sınıfı (`person, bicycle, car, motorcycle, bus, truck`), kutular (`bbox_xyxy`, KITTI standardı `yükseklik ≥ 25 px`, `genişlik ≥ 20 px`) ve `in_own_lane` (*kendi şeridimizde*) etiketi.

## Değerlendirme Komutu (Konteyner İçinde)

```bash
python3 backend/entegrasyon/degerlendirme.py
```

Betik mevcut tüm kurulumları ve etiket dosyalarını otomatik algılar; şerit, engel ve çevrimdışı GPU/CPU FPS özetini `outputs/degerlendirme/` altına JSON ve Markdown olarak yazar.
