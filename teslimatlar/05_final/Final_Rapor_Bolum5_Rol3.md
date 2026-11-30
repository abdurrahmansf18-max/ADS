# Final Raporu — Bölüm 5 ve Entegrasyon (Rol 3: Engel Tespiti, Takip, TTC ve Arayüz)

**Hazırlayan:** Abdurrahman El Savvaf (230205907 · Rol 3 + Proje Yöneticisi) · Kod: `5.1–5.5`, `backend/entegrasyon/main.py`, `degerlendirme.py`, `frontend/`

---

## 5. Engel Tespiti, Çoklu Nesne Takibi, Yaklaşma Hızı / TTC ve Çarpışma Riski

### 5.1. YOLO Nesne Tespiti ve 6-Sınıf Uyumu (`5.1`–`5.4`)
- **Model ve otomatik cihaz seçimi (`5.1`):** COCO ön-eğitimli `yolo11n.pt` (`imgsz = 640`, `NMS IoU = 0.7`, `conf ≥ 0.25`) kullanılır. `5.1` açılışta GPU ve CPU sürelerini kısa bir ölçümle karşılaştırır (RTX 4060 Laptop GPU `4.0 ms/kare` vs CPU `24.2 ms/kare`) ve hızlı cihazı otomatik seçer.
- **6-sınıf uyumu (`5.3`, `PR #6`):** Revize proje önerisiyle tam uyum için hedef yol engeli sınıfları `CLASSES = (0, 1, 2, 3, 5, 7)` (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) olarak güncellenmiştir (`bicycle` eklendi). Genel güven eşiği `0.45` ve hassas sınıflar için sınıf bazlı eşikler uygulanır.
- **Temas noktası çıkarımı (`5.2`):** Her kutunun yer düzlemine en yakın alt-orta noktası `((x1 + x2) / 2, y2)` hesaplanır; görüntü alt kenarından kesilen kutular `bottom_truncated` ile işaretlenir.

### 5.2. Ultralytics Çoklu Nesne Takibi ve Çevrimdışı Çalışma (`5.1` → `5.5`, `PR #9`)
- **ByteTrack entegrasyonu:** `5.1` içindeki `track()` ve `main.py`, Ultralytics gömülü **ByteTrack** (`bytetrack.yaml`, `persist=True`) takipçisini yalnız hedef 6 yol sınıfı üzerinde çalıştırarak kareler arası kalıcı kimlik (`track_id`) üretir. Bağımsız görüntüler veya videolar arasında `reset_tracker()` takipçi belleğini ve kimlik sayacını sıfırlar.
- **Çevrimdışı `lap` uyumluluk katmanı (`_ensure_tracker_lap`):** `ads-cv-lab` konteyneri çevrimdışı çalıştığı ve opsiyonel `lap` paketi kurulu olmadığı için, `lap` yoksa Ultralytics’in kendi saf NumPy doğrusal atama çözücüsü (`ultralytics.utils.ops.linear_sum_assignment`, Jonker–Volgenant / Crouse 2016) üzerine `(n + m) × (n + m)` genişletilmiş maliyet matrisli `lapjv` köprüsü otomatik devreye girer. Böylece Docker imajını büyütmeden veya ağa çıkmadan ByteTrack tam kararlılıkla çalışır.
- **Bağımsız zincir aktarımı:** `track_id` ve `fps` alanları `5.1 --track → 5.2 → 5.3 → 5.5` bağımsız komut satırı akışında da korunur.

### 5.3. Şerit–Engel İlişkilendirme, Yaklaşma Hızı, TTC ve Risk Eşikleri (`5.5`, `PR #9`)
- **Kuş bakışı ilişkilendirme:** Kutunun alt-orta noktası `1.2` perspektif matrisi `M` ile kuş bakışına taşınır (`cv2.perspectiveTransform`). Aynı `y` yüksekliğinde sol ve sağ şerit polinomları arasında (`x_sol < x < x_sağ`) kalan nesneler `"seritte"`, dışındakiler `"disinda"` (yan şerit / karşı yön), kuş bakışı alanı dışındakiler `"bolge_disi"` olarak sınıflandırılır. İleri mesafe `d = (H_bev − y_bev) × ym_per_pix + offset_m` ile bulunur.
- **Yaklaşma hızı ve TTC (`ApproachTracker`):** Her `track_id` için son `5` karenin `(t, d)` geçmişi tutulur; boş karelerde de zaman damgası `dt = 1 / FPS` ilerletilir ve `10` kareden uzun kaybolan kimlikler sıfırlanır. Kısa pencerede en küçük kareler doğrusal eğimi (`slope = dd/dt`) hesaplanır:
  - `yaklaşma_hızı = −dd/dt` (`+`: yaklaşıyor, `−`: uzaklaşıyor).
  - `yaklaşma_hızı > 0.5 m/s` (gürültü alt sınırı) ise `TTC = d / yaklaşma_hızı` (sn); duran veya uzaklaşan nesnelerde `TTC = NaN`.
- **Mesafe + TTC birleşik risk eşikleri (`classify_risk`):** Risk yalnız **kendi şeridimizdeki (`"seritte"`)** nesnelere atanır; yan şerit veya karşı yöndeki nesneler her zaman `"yok"` kalır:
  - **Kırmızı (Yüksek Risk):** `mesafe < 10 m` **veya** (`yaklaşıyor` ve `TTC ≤ 2.0 sn`) — sürücü tepki süresi (~1.0–1.5 sn) + acil fren payı.
  - **Sarı (Orta Risk):** `10 m ≤ mesafe < 25 m` **veya** (`yaklaşıyor` ve `2.0 sn < TTC ≤ 4.0 sn`) — erken uyarı ve hız ayarlama penceresi.
  - **Yeşil (Güvenli):** `mesafe ≥ 25 m` **ve** (`TTC > 4.0 sn` veya nesne duruyor/uzaklaşıyor).
- **Birim doğrulaması:** 14 sınır durumlu `classify_risk` matrisi, `ApproachTracker` (yaklaşan/uzaklaşan/sabit/boş kare/uzun kopma/`reset`) ve sentetik yaklaşma testleri (`kolay_video` `19→11 m` @ `10 m/s`: `sari → kirmizi`, `TTC = 1.10 sn`; `zor_video` `30→26 m` @ `10 m/s`: `yesil → sari`, `TTC = 2.60 sn`) konteynerde geçti.

### 5.4. 3-Video Engel Doğrulama Sonuçları ve Çevrimdışı FPS (`degerlendirme.py`, `PR #11`)
Rol 2 ile ortak 50 kare/video kuralıyla (`round(i·(N−1)/49)`) toplam **150 karede 240 nesne** görsel olarak denetlenip etiketlenmiştir (`KITTI` standardı `yükseklik ≥ 25 px`, `genişlik ≥ 20 px`; çift kutu ve yanlış pozitifler temizlenmiş, `viraj_video`’da kaçırılan 2 motosiklet/sürücü sahnesi koordinat ızgarasıyla elle eklenmiştir).

| Video / Koşul | Etiketli GT (50 kare) | TP / FP / FN (KITTI) | Precision (KITTI / Ham) | Recall | F1 | Kendi Şeridimizde (TP / Kare, Hedef ≥ %85) | Tekil Takip Kimliği | GPU Kararlı FPS | CPU Kararlı FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kolay_video` (1260 kare) | 78 (`car`) | 70 / 0 / 8 | **%100.0** / %98.6 | %89.7 | %94.6 | **%100.0** / **%100.0** | 25 | **25.0 FPS** (40.0 ms) | 21.2 FPS (47.2 ms) |
| `zor_video` (484 kare) | 129 (`car`) | 90 / 0 / 39 | **%100.0** / %88.2 | %69.8 | %82.2 | **%100.0** / **%100.0** | 55 | **30.1 FPS** (33.3 ms) | 20.4 FPS (48.9 ms) |
| `viraj_video` (1199 kare) | 33 (`16 car, 9 moto, 8 person`; 9’u şeritte) | 14 / 0 / 19 | **%100.0** / %100.0 | %42.4 | %59.6 | **%85.7** / **%90.0** | 19 | **23.6 FPS** (42.4 ms) | 19.7 FPS (50.8 ms) |

### 5.5. Engel Hattı Başarısız / Zorlu Örnek Analizi
1. **Orta bariyer arkası kısmi örtülme (`kolay_video` ve `zor_video`):** Kaçırılan (`FN`) araçların neredeyse tamamı karşı şeritte beton bariyer arkasında yalnız tavan/cam kesiti görünen (`h = 25–32 px`) araçlardır; kendi yönümüzdeki araçlarda tespit ve takip kararlıdır, yan şeritten yanlış çarpışma alarmı `0`’dır.
2. **Koyu gölge ve güneş parlamasında küçük motosiklet (`viraj_video`, kare `122`, `147`, `1149`):** `yolo11n@640` hafif nano modeli ve yüksek kesinlikli `conf ≥ 0.45` filtresi koyu orman gölgesindeki motosiklette (`motorcycle` recall `%11.1`) kaçırmaya yol açarken sıfır yanlış pozitif (`Precision %100.0`) sağlamaktadır.
3. **Keskin virajda kuş bakışı menzil sınırı (`viraj_video`):** Araç kaputunu dışlamak için seçilen kuş bakışı yamuğu `5.29 m` ileri menzile sahiptir; bu nedenle öndeki motosiklet uzaklaştığında `bolge_disi` kalmakta, yakınlaştığı 2 karede ise yüksek risk (`kirmizi`) ile doğru uyarılmaktadır.

### 5.6. Uçtan Uca Entegrasyon ve Streamlit Arayüzü
- `backend/entegrasyon/main.py`, 20 gereksinimi (`1.1–5.5`) tek akışta birleştirir; 19 sütunlu CSV çıktısı şerit, sapma, eğrilik, en yakın engel mesafesi, takip kimliği, yaklaşma hızı, TTC ve risk bilgisini kaydeder.
- `frontend/` (Streamlit arayüzü) tek yönlü katman mimarisini koruyarak 3 kurulumu (`kolay_video`, `zor_video`, `viraj_video`) otomatik listeler, yeni `5.5` TTC eşiklerini ve takip durumunu sabit ayarlar tablosunda gösterir ve tarayıcı uyumlu H.264 çıktı üretir.
