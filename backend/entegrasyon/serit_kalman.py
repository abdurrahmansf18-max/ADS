"""
[V2] Şerit için zamansal Kalman filtresi (Rol 2).

Ne işe yarar:
    Her karede ölçülen sol ve sağ şerit polinomlarını (x = A*y^2 + B*y + C, kuş bakışı piksel) zamanda
    yumuşatır. Son n karenin düz ortalamasına (main.py SMOOTH_FRAMES) alternatiftir: ortalama her kareye
    aynı ağırlığı verir ve şerit kayarken geride kalır; Kalman ise ölçümün ne kadar güvenilir olduğunu
    (ölçüm gürültüsü) ve şeridin kareden kareye ne kadar değişebileceğini (süreç gürültüsü) dengeler.

Nasıl çalışır:
    1. Polinomun A, B, C katsayıları çok farklı ölçeklerde olduğu için (A ~ 1e-4, C ~ 300) doğrudan
       filtrelenmez. Bunun yerine her şeridin 3 satırdaki (alt, orta, üst) x konumu filtrelenir. 2. derece
       polinom bu 3 noktadan tek türlü geçtiği için bu, katsayıları filtrelemenin piksel cinsinden halidir.
    2. Her konum için sabit hızlı model: durum [x, v] (konum ve kare başına kayma).
         Tahmin : x <- x + v,  P <- F P F^T + Q
         Düzelt : K = P H^T / (H P H^T + R),  durum <- durum + K (ölçüm - x),  P <- (I - K H) P
    3. Kare reddedildiyse (ölçüm yok) kayma hızı sıfırlanır ve yalnız tahmin yapılır: şerit son konumunda
       tutulur. (Hız korunsaydı şerit reddedilen karelerde kaymaya devam edip sonraki ölçümde geri sıçrıyordu;
       zor videoda sapma titremesi 1.00 cm'den 0.82 cm'ye indi.) Filtrelenmiş 3 noktadan polinom geri kurulur.

Bağlantılar:
    main.py (LanePipeline) TEMPORAL_FILTER = "kalman" seçildiğinde bu sınıfı kullanır.
"""

import numpy as np

# Ölçüm gürültüsü (piksel, std): tek karede ölçülen şerit konumunun tipik hatası.
# Süreç gürültüsü (piksel / kare^2, std): şeridin kareden kareye kayma hızının ne kadar değişebileceği.
# Değerler 3 videonun doğrulama setinde denenerek seçildi (R = 12-40 px, q = 0.05-1): q küçüldükçe titreme
# azalır ama şerit geride kalır (hata artar); 20 / 0.2 ikisi arasında denge.
MEAS_STD_PX = 20.0
ACCEL_STD_PX = 0.2

# Hal geçişi (dt = 1 kare) ve ölçüm matrisi: yalnız konum ölçülür.
F = np.array([[1.0, 1.0], [0.0, 1.0]])
H = np.array([1.0, 0.0])


class LaneKalman:
    """Sol ve sağ şeridin 3 satırdaki x konumu için 6 bağımsız sabit hızlı Kalman filtresi."""

    def __init__(self, height, meas_std_px=MEAS_STD_PX, accel_std_px=ACCEL_STD_PX):
        self.ys = np.array([height - 1.0, (height - 1.0) / 2.0, 0.0])   # alt, orta, üst satır
        self.R = float(meas_std_px) ** 2
        # Ayrık beyaz gürültülü ivme modeli (dt = 1): Q = q^2 [[1/4, 1/2], [1/2, 1]]
        self.Q = float(accel_std_px) ** 2 * np.array([[0.25, 0.5], [0.5, 1.0]])
        self.reset()

    def reset(self):
        self.x = None   # (6, 2): her (şerit, satır) için [konum, hız]
        self.P = None   # (6, 2, 2)

    def _positions(self, fits):
        """(sol, sağ) polinomları -> 6 konum (sol alt/orta/üst, sağ alt/orta/üst)."""
        return np.concatenate([np.polyval(fit, self.ys) for fit in fits])

    def _fits(self):
        """Filtrelenmiş 6 konumdan (sol, sağ) 2. derece polinomları kurar."""
        xs = self.x[:, 0]
        return np.polyfit(self.ys, xs[:3], 2), np.polyfit(self.ys, xs[3:], 2)

    def step(self, fits):
        """Bir kare ilerler. fits: bu karede kabul edilen (sol, sağ) polinomlar ya da None (ölçüm yok).
        Dönüş: filtrelenmiş (sol, sağ) polinomlar; filtre henüz hiç ölçüm görmediyse None."""
        if self.x is None:
            if fits is None:
                return None
            z = self._positions(fits)
            self.x = np.stack([z, np.zeros_like(z)], axis=1)
            self.P = np.tile(np.diag([self.R, self.R]), (len(z), 1, 1))  # ilk hız bilinmiyor
            return self._fits()

        if fits is None:
            self.x[:, 1] = 0.0   # ölçüm yok: şerit son konumunda tutulur (hız sıfırlanır)

        # Tahmin: x <- F x,  P <- F P F^T + Q
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + self.Q

        if fits is not None:
            # Düzeltme: K = P H^T / (H P H^T + R)
            z = self._positions(fits)
            ph = self.P @ H                                   # (6, 2)
            s = ph @ H + self.R                               # (6,)
            k = ph / s[:, None]                               # Kalman kazancı (6, 2)
            self.x = self.x + k * (z - self.x[:, 0])[:, None]
            self.P = self.P - k[:, :, None] * ph[:, None, :]  # (I - K H) P
        return self._fits()
