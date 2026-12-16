# Final Raporu — Bölüm 2 ve Bölüm 4 (Rol 2: Şerit Tespiti ve Deney)

**Hazırlayan:** Beşşar Elcasim (Rol 2) · Kod: `backend/entegrasyon/main.py`, `serit_kalman.py`, `serit_dogrulama.py`, `2.3 sliding_windows.py`

---

## 2. Şerit Tespiti (Yöntem)

### 2.1 Şerit maskesi
Her kare önce lens bozulmasına karşı düzeltilir (1.1). İkili şerit maskesi iki kaynağın OR birleşimidir (4.4):
- **Renk eşikleme (4.2):** beyaz çizgi için HLS uzayının L kanalı, sarı çizgi için HLS-S ve LAB-B kanalları.
  İsteğe bağlı olarak L kanalına **CLAHE** (yerel kontrast artırma) uygulanabilir; varsayılan kapalıdır.
- **Kenar bilgisi (4.3):** 4.1 ile yumuşatılmış karede Sobel-x gradyanı; gölge sınırlarını ayıklamak için çift kenar kontrolü.

Maske perspektif matrisiyle (M, 1.2) kuş bakışına çevrilir. Kuş bakışında şeritler paralel ve dikey göründüğü için piksel–metre ölçeklemesi ve polinom uydurma doğru yapılabilir.

### 2.2 Şerit piksellerinin bulunması ve polinom
İlk karede **kayan pencere** (2.3) kullanılır: maskenin alt yarısının sütun histogramındaki iki tepe şeritlerin başlangıcıdır; buradan yukarı doğru 9 pencere, içlerindeki piksellerin ortalamasına kaydırılarak şerit izlenir. Bulunan piksellere `x = A·y² + B·y + C` biçiminde 2. derece polinom uydurulur (2.4).

**[V2] Önceki polinom çevresinde arama:** Bir önceki kare kabul edildiyse şerit sıfırdan aranmaz; önceki polinomun ±102 piksel (görüntü genişliğinin %8'i) çevresindeki pikseller alınır (`search_around_poly`). Bu arama kontrollerden geçemezse sistem güvenli biçimde kayan pencereye döner; reddedilen karenin polinomu sonraki kareye aktarılmaz.

### 2.3 Akıl sağlığı kontrolleri
Bir karenin ölçümü üç kontrolden geçerse kabul edilir:
1. Polinom uydurulabilmeli (yeterli piksel ve dikey açıklık).
2. Şerit genişliği alt, orta ve üst satırda gerçek genişliğin ±%20'si içinde olmalı (3.66 m için 2.93–4.39 m); bu aynı zamanda paralelliği denetler.
3. **[V2] Sol–sağ eğrilik tutarlılığı** (3.3 `classify`): iki şerit zıt yöne bükülemez ve yarıçap oranı (büyük R / küçük R) 5'i aşamaz. R > 1000 m olan şerit düz sayılır. Eşik 5 deneyle seçilmiştir: 3.3'ün uyarı eşiği (2.0) iyi ışıklı videoda bile karelerin ~%40'ını reddetmiştir.

### 2.4 Zamansal yumuşatma: ortalama ve [V2] Kalman filtresi
Reddedilen karede şerit kaybolmasın diye geçmiş kullanılır. İki yöntem vardır (`--temporal`):

- **Ortalama (varsayılan):** son 8 kabul edilen karenin polinomlarının ortalaması.
- **[V2] Kalman filtresi (`serit_kalman.py`):** Polinom katsayıları çok farklı ölçeklerde olduğundan (A ~ 10⁻⁴, C ~ 300) doğrudan filtrelenmez. Her şeridin **3 satırdaki (alt, orta, üst) x konumu** filtrelenir; 2. derece polinom bu 3 noktadan tek türlü geçtiği için bu, katsayıları piksel cinsinden filtrelemekle aynıdır. Her konum için sabit hızlı model kullanılır:
  - Durum: `[x, v]` (konum ve kare başına kayma), `F = [[1, 1], [0, 1]]`, ölçüm yalnız konum (`H = [1, 0]`).
  - Tahmin: `x ← F·x`, `P ← F·P·Fᵀ + Q`; düzeltme: `K = P·Hᵀ / (H·P·Hᵀ + R)`, `x ← x + K·(z − H·x)`.
  - Ölçüm gürültüsü R = 20 px (std), süreç gürültüsü q = 0.2 px/kare². Kare reddedildiğinde hız sıfırlanır ve şerit son konumunda tutulur.

---

## 4. Deneyler ve Değerlendirme (Şerit)

### 4.1 Doğrulama seti
Rol 3 ile ortak kural gereği her videoda 0 tabanlı, eşit aralıklı 50 kare seçildi: `round(i·(N−1)/49)`, i = 0…49 (kolay: 0, 26, …, 1259; zor: 0, 10, …, 483; viraj: 0, 24, …, 1198). Kareler undistort edilip kuş bakışına (1280×720) çevrildi. Her karede sol ve sağ şeridin konumu önce görsel olarak işaretlendi, ardından noktalar ±36 piksel içindeki boya çizgisinin merkezine hizalandı. Kesikli çizginin boşluklarına ve görünmeyen bölgelere nokta konmadı. Viraj videosundaki çift sarı çizgide iki çizginin ortası alındı. Bütün etiketler karelerin üzerine çizilerek tek tek kontrol edildi.

Dosyalar: `data/uretilen_veri/dogrulama/<kurulum>_serit_etiket.json` (`frame_index`, `lane_visible`, `left_points`, `right_points`). `lane_visible`, iki şeritte de en az 2 nokta varsa `true`'dur. Viraj videosunda aşırı ışık nedeniyle şeridin görünmediği 9 kare `false` işaretlendi (41 görünür kare).

### 4.2 Metrikler
- **Ortalama yatay hata:** çizilen (yumuşatılmış) polinomun etiket noktalarının y'sindeki x değeri ile etiket x'i arasındaki mutlak farkın ortalaması (px; cm = px × xm). Yalnız şerit çizilen karelerde hesaplanır.
- **Doğru tespit edilen kare:** etikette şerit görünüyor, hat bir şerit çiziyor ve ortalama yatay hata eşik içinde; proje hedefi olan sıkı **≤ 20 px (~11.4 cm)** eşiği ile **≤ 30 px (~17 cm)** tolerans eşiği birlikte raporlanır.
- **Sapma titremesi:** ardışık karelerde yanal sapma farkının standart sapması (cm); küçük = daha kararlı.

Komut (konteynerde): `python -B serit_dogrulama.py --temporal ortalama kalman` ve `python -B serit_dogrulama.py --ablasyon`.

### 4.3 Doğrulama sonuçları

| Video (yumuşatma) | Doğru kare (≤ 20 px) | Doğru kare (≤ 30 px) | Ort. yatay hata | Sapma titremesi (std) |
|---|---|---|---|---|
| kolay_video (ortalama) | 48/50 (%96.0) | 49/50 (%98.0) | 7.3 px (4.2 cm) | 0.64 cm |
| kolay_video (kalman) | 49/50 (%98.0) | 50/50 (%100.0) | 7.2 px (4.1 cm) | 0.63 cm |
| zor_video (ortalama) | 45/50 (%90.0) | 45/50 (%90.0) | 8.5 px (4.9 cm) | 0.60 cm |
| zor_video (kalman) | 45/50 (%90.0) | 45/50 (%90.0) | 7.9 px (4.6 cm) | 0.82 cm |
| viraj_video (ortalama) | 19/41 (%46.3) | 25/41 (%61.0) | 20.9 px (11.7 cm) | 0.94 cm |
| viraj_video (kalman) | 22/41 (%53.7) | 26/41 (%63.4) | 16.9 px (9.5 cm) | 1.65 cm |

Hedeflerle karşılaştırma: iyi ışıkta doğru kare ≥ %90 (**%96.0 / %98.0 ✓**, Kalman **%98.0 / %100.0 ✓**), gölgede ≥ %75 (**%90.0 ✓**), ortalama yatay hata ≤ 20 px (kolay **7.3 ✓**, zor **8.5 ✓**, viraj ortalama **20.9 ✗**, Kalman **16.9 ✓**). Keskin virajlı ve aşırı ışıklı üçüncü videoda varsayılan ortalamada hedefin altında kalındı; Kalman filtresi ortalama yatay hatayı hedefin altına çekti (bkz. 4.6).

### 4.4 Zorunlu gölge/ışık ablasyonu (zor_video, 50 doğrulama karesi)
Adımlar sırayla eklendi; 1–3. adımlarda zamansal kısım kapalıdır (her kare tek başına; reddedilen karede önceki kare kullanılmaz).

| Adım | Doğru kare (≤ 20 px) | Doğru kare (≤ 30 px) | Ort. yatay hata | Sapma titremesi (std) |
|---|---|---|---|---|
| 1) Yalnız renk eşikleme | 37/50 (%74) | 37/50 (%74) | 3.4 px (2.0 cm) | 1.25 cm |
| 2) + Kenar/gradyan | 30/50 (%60) | 30/50 (%60) | 4.2 px (2.4 cm) | 1.67 cm |
| 3) + CLAHE (4.2 L kanalı) | 29/50 (%58) | 30/50 (%60) | 4.2 px (2.4 cm) | 2.13 cm |
| 4) + Zamansal yumuşatma (önceki polinom + son 8 kare) | 46/50 (%92) | 47/50 (%94) | 8.4 px (4.9 cm) | 0.80 cm |
| 5) + Kalman (V2, ortalama yerine) | 46/50 (%92) | 47/50 (%94) | 8.1 px (4.7 cm) | 1.14 cm |

Ek kontrol (zamansal açık): yalnız renk 47/50, 7.6 px, 0.66 cm; renk + kenar (CLAHE yok, ana hattın varsayılanı) 45/50, 8.5 px, 0.60 cm.

**Yorum:**
- **En büyük katkı zamansal adımdan gelir** (%58–60 → %92–94). Gölgeli videoda tek kare çoğu zaman tek başına yetersizdir; önceki polinom çevresinde arama ve geçmiş, reddedilen karelerde şeridi korur.
- **Kenar/gradyan bu videoda doğru kare oranını düşürdü** (%74 → %60). Sobel-x, asfalttaki çatlak ve derzleri ve gölge kenarlarını da şerit pikseli sayıyor; uydurulan polinom bozulup genişlik ya da eğrilik kontrolünde reddediliyor. Zamansal sistemde de yalnız renk biraz daha iyi (47 / 45 kare), ancak kenar dalı titremeyi azaltıyor (0.66 → 0.60 cm).
- **CLAHE doğru kare sayısını değiştirmedi**, tek kare titremesini artırdı (1.67 → 2.13 cm). Sabit beyaz eşiği (L ≥ 200) CLAHE sonrası parlayan gölge içi dokuyu da beyaz sayıyor; CLAHE ile birlikte eşiğin yeniden ayarlanması gerekir.
- Hata sütunu yalnız çizilen karelerde hesaplandığı için 1–3. adımlarda düşüktür: bu adımlar zor kareleri hiç çizmez, yalnız kolay kareler hataya girer.

### 4.5 Kalman öncesi / sonrası
Kalman, 8 karelik ortalamaya göre şeridi **daha doğru** izler (hata: kolay 7.3 → 7.2 px, zor 8.5 → 7.9 px, viraj 20.9 → 16.9 px; viraj doğru kare ≤ 20 px: 19 → 22, ≤ 30 px: 25 → 26), çünkü ortalama şerit kayarken geride kalır. Bedeli, zor ve viraj videolarında **daha fazla sapma titremesidir** (zor 0.60 → 0.82 cm, viraj 0.94 → 1.65 cm); kolay videoda titreme aynıdır (0.64 → 0.63 cm).

Parametre seçimi doğrulama setinde denenerek yapıldı (R = 12–40 px, q = 0.05–1): q küçüldükçe titreme azalır ama hata artar (ör. R = 40, q = 0.05: kolay 0.46 cm / 12.7 px). Reddedilen karede hızın korunması zor videoda titremeyi 1.00 cm'ye çıkarıyordu; hızın sıfırlanması bunu 0.82 cm'ye indirdi. Bu ödünleşim nedeniyle varsayılan **ortalama** bırakıldı; Kalman `--temporal kalman` ile seçilebilir.

### 4.6 Başarısız / zor kare analizi (varsayılan hat)
- **kolay_video (1/50):** kare 1002 — açık renkli beton zeminde sarı çizginin karşıtlığı düşük; genişlik kontrolü ölçümü reddetti, geçmişten çizilen şerit 30 px sınırında kaldı.
- **zor_video (5/50):** kare 0 — ilk kare, geçmiş yok ve sağ kesikli çizginin dikey açıklığı yetersiz. Kareler 128, 138, 148 — köprü altındaki koyu gölge: sol şeritte yeterli piksel ya da dikey açıklık yok; ölçümsüz kare sayısı 16'yı aşınca geçmiş silindi. Kare 168 — gölgeden çıkışta genişlik kontrolü reddetti.
- **viraj_video (16/41):** başarısızlıkların çoğu genişlik kontrolünden (11 kare). Keskin virajlarda (ör. 978, 1100) şerit kuş bakışı görüntünün dışına taşıyor ve üst satırdaki genişlik bozuluyor; sağ kenarda çalılık ve parlak zemin yanlış piksel ekliyor. Aşırı ışıkta (587, 709, 905) çizgiler beyaza karışıyor. Kareler 0, 831, 856'da sol–sağ eğrilik tutarsız bulundu (gerçek keskin virajda iki şeridin yarıçapı farklı ölçülüyor). Kare 220'de şerit çizildi ama 44 px hatalı (gölge içinde yanlış pikseller).

### 4.7 Sınırlılıklar
- Etiketler yaklaşık noktalardır (boya merkezine hizalanmış, ±birkaç piksel); hata değerleri bu belirsizliği içerir.
- Kalman parametreleri aynı doğrulama setinde seçildi; ayrı bir test seti yoktur.
- Viraj videosunda 3.66 m varsayılan şerit genişliği ve ±%20 bant keskin virajda üst satır için dar kalıyor; bu videoya özel kurulum ya da yalnız alt/orta satıra bakan genişlik kontrolü iyileştirme olabilir.
