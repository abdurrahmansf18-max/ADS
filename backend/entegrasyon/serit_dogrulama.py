"""
[V2] Şerit doğrulaması ve zorunlu gölge/ışık ablasyonu (Rol 2).

Ne işe yarar:
    Ana hattın (main.py LanePipeline) bulduğu şeridi elle etiketlenmiş doğrulama kareleriyle karşılaştırır:
      - doğru tespit edilen kare oranı (etikette şerit görünen kareler içinde),
      - kuş bakışı ortalama yatay hata (piksel ve cm),
      - kareler arası yanal sapma değişiminin standart sapması (cm; titreme ölçüsü).
    --ablasyon ile gölgeli videoda (zor_video) yöntem adım adım açılarak her adımın katkısı ölçülür:
      1) yalnız renk eşikleme -> 2) + kenar/gradyan -> 3) + CLAHE (4.2 L kanalı) -> 4) + zamansal yumuşatma
      -> 5) + Kalman (V2, zamansal yumuşatma olarak ortalama yerine).

Nasıl çalışır:
    1. Video baştan sona sırayla işlenir (zamansal adımlar önceki karelere bağlı olduğu için).
    2. Etiketli karelerde çizilen polinom, etiket noktalarının y'sinde hesaplanır; |x_tahmin - x_etiket|
       ortalaması o karenin hatasıdır (sol ve sağ noktalar birlikte).
    3. Kare doğru sayılır: etikette iki şerit de görünüyor (lane_visible), hat bir şerit çiziyor ve
       ortalama yatay hata <= DOGRU_ESIK_PX.
    4. Titreme: ardışık karelerde yanal sapma farkının standart sapması (cm).

Bağlantılar:
    Alır : data/uretilen_veri/dogrulama/<kurulum>_serit_etiket.json (frame_index, lane_visible,
           left_points, right_points; kuş bakışı 1280x720), videolar ve kurulum dosyaları.
    Verir: ekrana tablo + outputs/serit_dogrulama/<ad>.csv ve .md

Parametreler:
    --kurulum     Değerlendirilecek video(lar): kolay_video, zor_video, viraj_video (varsayılan: üçü).
    --temporal    Ana hattın zamansal yumuşatması: ortalama ya da kalman (karşılaştırma için ikisi de verilebilir).
    --ablasyon    Zorunlu ablasyon tablosu (varsayılan video zor_video).
    --esik-px     Doğru kare için en büyük ortalama yatay hata (varsayılan: DOGRU_ESIK_PX).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
import main as M  # noqa: E402

# =============================================================================
# AYARLAR
# =============================================================================
DATA_DIR = M.DATA_DIR
LABEL_DIR = DATA_DIR / "uretilen_veri" / "dogrulama"
SETUP_DIR = DATA_DIR / "uretilen_veri" / "kurulum_dosyalari"
VIDEOS = {
    "kolay_video": DATA_DIR / "ortam_verisi" / "videolar" / "kolay_video" / "kolay_video_iyi_isik.mp4",
    "zor_video": DATA_DIR / "ortam_verisi" / "videolar" / "zor_video" / "zor_video_golge_zemin.mp4",
    "viraj_video": DATA_DIR / "ortam_verisi" / "videolar" / "viraj_video" / "harder_challenge_video.mp4",
}
KURULUMLAR = ("kolay_video", "zor_video", "viraj_video")
ABLASYON_KURULUM = "zor_video"   # Issue #3: gölgeli videonun doğrulama seti
# Doğru kare eşiği: kuş bakışında ortalama yatay hata (px). 30 px ~ 17 cm (xm ~ 0.0057 m/px).
DOGRU_ESIK_PX = 30.0
OUTPUT_DIR = M.PROJECT_ROOT / "outputs" / "serit_dogrulama"

# Ablasyon adımları: (ad, gradyan, CLAHE, zamansal, yumuşatma türü)
ABLASYON = (
    ("1) Yalnız renk eşikleme", False, False, False, "ortalama"),
    ("2) + Kenar/gradyan", True, False, False, "ortalama"),
    ("3) + CLAHE (4.2 L kanalı)", True, True, False, "ortalama"),
    ("4) + Zamansal yumuşatma (önceki polinom + son 8 kare)", True, True, True, "ortalama"),
    ("5) + Kalman (V2, ortalama yerine)", True, True, True, "kalman"),
)


class AblasyonHatti(M.LanePipeline):
    """Ablasyon için ana hat: maske dalları (gradyan, CLAHE) ve zamansal kısım açılıp kapatılabilir.
    main.py'nin varsayılan davranışı değişmez; yalnız bu deneyde kullanılır."""

    def __init__(self, setup, gradient=True, clahe=False, temporal=True, temporal_filter="ortalama"):
        d = SETUP_DIR / setup
        super().__init__(d / "kalibrasyon.npz", d / "perspektif.npz", d / "olcek.npz",
                         smooth_frames=M.SMOOTH_FRAMES if temporal else 1, obstacles=False,
                         prior_search=temporal, temporal_filter=temporal_filter)
        self.use_gradient = gradient
        self.clahe = (cv2.createCLAHE(clipLimit=self.args42.clahe_clip,
                                      tileGridSize=(self.args42.clahe_tiles, self.args42.clahe_tiles))
                      if clahe else None)
        if not temporal:
            self.max_misses = 0   # zamansal yok: reddedilen karede önceki kare de kullanılmaz

    def _mask(self, undistorted):
        if self.use_gradient:
            return super()._mask(undistorted)
        # Yalnız renk (4.2): gradyan dalı (4.3) ve 4.4 birleştirmesi yok.
        color_input = self.m["4.1"].smooth(undistorted, self.args41) if self.blur_target == "both" else undistorted
        channels = self.m["4.2"].channel_images(color_input, self.clahe)
        _, color = self.m["4.2"].channel_masks(channels, self.args42)
        cleaned = self.m["4.4"].clean(color > 0, self.args44.morph, self.args44.morph_ksize, self.args44.morph_shape)
        return cleaned.astype(np.uint8) * 255


def load_labels(setup):
    path = LABEL_DIR / f"{setup}_serit_etiket.json"
    if not path.exists():
        raise FileNotFoundError(f"Etiket dosyası yok: {path}")
    records = json.loads(path.read_text(encoding="utf-8"))
    return {int(r["frame_index"]): r for r in records}


def frame_error(lane_fits, record):
    """Etiket noktalarında |x_tahmin - x_etiket| ortalaması (px). Sol noktalar sol, sağ noktalar sağ polinomla."""
    errors = []
    for fit, key in zip(lane_fits, ("left_points", "right_points")):
        points = np.asarray(record[key], dtype=np.float64).reshape(-1, 2)
        if len(points):
            errors.extend(np.abs(np.polyval(fit, points[:, 1]) - points[:, 0]))
    return float(np.mean(errors)) if errors else float("nan")


def evaluate(pipeline, setup, labels, esik_px):
    """Videoyu baştan sona işler; etiketli karelerde hata, bütün karelerde sapma titremesi toplanır."""
    capture = cv2.VideoCapture(str(VIDEOS[setup]))
    if not capture.isOpened():
        raise OSError(f"Video açılamadı: {VIDEOS[setup]}")
    errors, offsets, index = {}, [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            _, result = pipeline.process_frame(frame)
            offsets.append(result.offset.offset_m if result.offset is not None else np.nan)
            if index in labels:
                errors[index] = frame_error(result.lane_fits, labels[index]) if result.lane_fits else np.nan
            index += 1
    finally:
        capture.release()
    visible = [f for f, r in labels.items() if r["lane_visible"]]
    errs = np.array([errors.get(f, np.nan) for f in visible])
    detected = np.isfinite(errs)
    correct = detected & (errs <= esik_px)
    offsets = np.array(offsets)
    jumps = np.diff(offsets)
    jumps = jumps[np.isfinite(jumps)]
    xm_cm = pipeline.xm * 100.0
    return {
        "kare": index, "gorunen": len(visible), "cizilen": int(detected.sum()), "dogru": int(correct.sum()),
        "dogru_oran": float(correct.mean()) if len(visible) else float("nan"),
        "hata_px": float(np.mean(errs[detected])) if detected.any() else float("nan"),
        "hata_cm": float(np.mean(errs[detected]) * xm_cm) if detected.any() else float("nan"),
        "titreme_cm": float(np.std(jumps) * 100.0) if len(jumps) else float("nan"),
    }


def table(rows, first):
    head = f"| {first} | Doğru kare | Ort. yatay hata | Sapma titremesi (std) |"
    lines = [head, "|---|---|---|---|"]
    for name, m in rows:
        lines.append(f"| {name} | {m['dogru']}/{m['gorunen']} (%{m['dogru_oran'] * 100:.0f}) | "
                     f"{m['hata_px']:.1f} px ({m['hata_cm']:.1f} cm) | {m['titreme_cm']:.2f} cm |")
    return "\n".join(lines)


def save(rows, name, first):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([first, "kare", "gorunen", "cizilen", "dogru", "dogru_oran", "hata_px", "hata_cm", "titreme_cm"])
        for row_name, m in rows:
            writer.writerow([row_name, m["kare"], m["gorunen"], m["cizilen"], m["dogru"], f"{m['dogru_oran']:.4f}",
                             f"{m['hata_px']:.2f}", f"{m['hata_cm']:.2f}", f"{m['titreme_cm']:.3f}"])
    (OUTPUT_DIR / f"{name}.md").write_text(table(rows, first) + "\n", encoding="utf-8")
    return OUTPUT_DIR / f"{name}.md"


def parse_args():
    p = argparse.ArgumentParser(description="Şerit doğrulaması (etiketlere göre) ve zorunlu ablasyon tablosu.")
    p.add_argument("--kurulum", nargs="+", choices=KURULUMLAR, default=list(KURULUMLAR),
                   help="Değerlendirilecek video(lar) (varsayılan: üçü)")
    p.add_argument("--temporal", nargs="+", choices=("ortalama", "kalman"), default=[M.TEMPORAL_FILTER],
                   help=f"Zamansal yumuşatma (varsayılan: {M.TEMPORAL_FILTER}); ikisi verilirse karşılaştırılır")
    p.add_argument("--ablasyon", action="store_true", help=f"Zorunlu ablasyon tablosu ({ABLASYON_KURULUM})")
    p.add_argument("--esik-px", type=float, default=DOGRU_ESIK_PX,
                   help=f"Doğru kare için en büyük ortalama yatay hata, px (varsayılan: {DOGRU_ESIK_PX})")
    args = p.parse_args()
    if args.esik_px <= 0:
        p.error("--esik-px pozitif olmalı.")
    return args


def main():
    args = parse_args()
    try:
        if args.ablasyon:
            labels = load_labels(ABLASYON_KURULUM)
            rows = []
            for name, gradient, clahe, temporal, filt in ABLASYON:
                pipe = AblasyonHatti(ABLASYON_KURULUM, gradient, clahe, temporal, filt)
                m = evaluate(pipe, ABLASYON_KURULUM, labels, args.esik_px)
                rows.append((name, m))
                print(f"  {name}: doğru {m['dogru']}/{m['gorunen']}, hata {m['hata_px']:.1f} px, "
                      f"titreme {m['titreme_cm']:.2f} cm")
            print(f"\nAblasyon — {ABLASYON_KURULUM} ({rows[0][1]['gorunen']} görünür doğrulama karesi, "
                  f"doğru: hata <= {args.esik_px:g} px)\n")
            print(table(rows, "Adım"))
            print(f"\nKaydedildi: {save(rows, 'ablasyon_' + ABLASYON_KURULUM, 'adim')}")
            return 0
        rows = []
        for setup in args.kurulum:
            labels = load_labels(setup)
            for filt in args.temporal:
                d = SETUP_DIR / setup
                pipe = M.LanePipeline(d / "kalibrasyon.npz", d / "perspektif.npz", d / "olcek.npz",
                                      obstacles=False, temporal_filter=filt)
                m = evaluate(pipe, setup, labels, args.esik_px)
                rows.append((f"{setup} ({filt})", m))
                print(f"  {setup} ({filt}): {m['kare']} kare | doğru {m['dogru']}/{m['gorunen']} "
                      f"(%{m['dogru_oran'] * 100:.0f}) | hata {m['hata_px']:.1f} px | titreme {m['titreme_cm']:.2f} cm")
        print(f"\nDoğrulama (doğru: hata <= {args.esik_px:g} px)\n")
        print(table(rows, "Video (yumuşatma)"))
        print(f"\nKaydedildi: {save(rows, 'dogrulama_' + '_'.join(args.temporal), 'video')}")
    except (OSError, ValueError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
