"""
ADS V2 — Bileşen bazlı değerlendirme ve çevrimdışı CPU/GPU FPS ölçüm betiği (G2.5).

Ne işe yarar:
    Tüm test videoları ve elle etiketlenmiş doğrulama seti (*_serit_etiket.json + *_engel_etiket.json)
    üzerinde proje önerisindeki tüm ölçülebilir başarı ölçütlerini tek komutta hesaplar ve raporlar:
      - Kamera kalibrasyonu ortalama reprojeksiyon hatası (RMS, px; hedef < 1.0 px)
      - Şerit tespit oranı (iyi ışık >= %90, gölge >= %75) ve kuş bakışı ortalama yatay hata (<= 20 px)
      - Yanal sapma kareler arası değişim standart sapması (cm) ve eğrilik sol–sağ tutarlılığı
      - YOLO ilgili 6 sınıf (person, bicycle, car, motorcycle, bus, truck) precision / recall / F1
      - "Kendi şeridimizde" kararının doğruluğu (hedef >= %85)
      - Çevrimdışı işlem hızı (GPU FPS ve CPU FPS, ısınma hariç kararlı hız + toplam hız)

Nasıl çalışır:
    Her kurulum için main.py içindeki LanePipeline sınıfını doğrudan çalıştırır; ana hattın kendi koduna
    müdahale etmeden tüm kare istatistiklerini ve doğrulama karelerindeki tahminleri toplar. Etiket
    dosyaları (şerit ve/veya engel) mevcutsa karşılık gelen metrikleri hesaplar, yoksa ilgili bölümü
    "etiket bekleniyor" olarak işaretler.

Kullanım (konteyner içinde):
    python3 backend/entegrasyon/degerlendirme.py
    python3 backend/entegrasyon/degerlendirme.py --setups kolay_video zor_video --cpu-frames 100
"""

import argparse
from collections import Counter
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import main as ana_hat  # noqa: E402
import moduller  # noqa: E402

# =============================================================================
# AYARLAR
# =============================================================================
PROJECT_ROOT = moduller.PROJECT_ROOT
DATA_DIR = PROJECT_ROOT / "data"
SETUPS_DIR = DATA_DIR / "uretilen_veri" / "kurulum_dosyalari"
VIDEOS_DIR = DATA_DIR / "ortam_verisi" / "videolar"
LABELS_DIR = DATA_DIR / "uretilen_veri" / "dogrulama"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "degerlendirme"

IOU_MATCH_THRESHOLD = 0.50    # YOLO kutu eşleştirme IoU eşiği (PASCAL VOC / KITTI standardı)
LANE_ERROR_LIMIT_PX = 20.0    # Kuş bakışı yatay şerit konum hata hedefi (px)
CPU_BENCH_FRAMES = 100        # CPU FPS ölçümünde işlenecek kare sayısı (0: tüm video)
TARGET_CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
# =============================================================================


def discover_setups(requested=None):
    """Kurulum dosyası (.npz) ve videosu hazır olan kurulum adlarını sırayla döndürür."""
    names = list(requested) if requested else sorted(p.name for p in SETUPS_DIR.iterdir() if p.is_dir())
    found = []
    for name in names:
        setup_dir = SETUPS_DIR / name
        video_dir = VIDEOS_DIR / name
        cal = setup_dir / "kalibrasyon.npz"
        persp = setup_dir / "perspektif.npz"
        scale = setup_dir / "olcek.npz"
        if not (cal.is_file() and persp.is_file() and scale.is_file() and video_dir.is_dir()):
            continue
        videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
        if not videos:
            continue
        found.append({
            "name": name,
            "video": videos[0],
            "calibration": cal,
            "perspective": persp,
            "scale": scale,
            "lane_labels": LABELS_DIR / f"{name}_serit_etiket.json",
            "obstacle_labels": LABELS_DIR / f"{name}_engel_etiket.json",
        })
    return found


def read_calibration_rms(cal_path):
    """1.1 kalibrasyon.npz içindeki RMS reprojeksiyon hatasını (px) okur."""
    with np.load(cal_path) as data:
        for key in ("rms_error", "reprojection_error", "rms"):
            if key in data.files:
                return float(data[key])
    return float("nan")


def box_iou(a, b):
    """İki [x1, y1, x2, y2] kutusu arasındaki IoU değerini hesaplar."""
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_lane_labels(path):
    """Rol 2'nin <kurulum>_serit_etiket.json dosyasını {frame_index: kayıt} biçiminde yükler."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    frames = raw["frames"] if isinstance(raw, dict) and "frames" in raw else raw
    by_idx = {}
    for item in frames:
        fi = int(item["frame_index"])
        by_idx[fi] = {
            "frame_index": fi,
            "lane_visible": bool(item.get("lane_visible", True)),
            "left_points": item.get("left_points", []),
            "right_points": item.get("right_points", []),
        }
    return {"meta": raw if isinstance(raw, dict) else {}, "by_index": by_idx}


def load_obstacle_labels(path):
    """Rol 3'ün <kurulum>_engel_etiket.json dosyasını {frame_index: nesne_listesi} biçiminde yükler."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    frames = raw["frames"] if isinstance(raw, dict) and "frames" in raw else raw
    min_box = raw.get("min_box_px", {"width": 20, "height": 25}) if isinstance(raw, dict) else {"width": 20, "height": 25}
    by_idx = {}
    for item in frames:
        fi = int(item["frame_index"])
        by_idx[fi] = list(item.get("objects", []))
    return {"meta": raw if isinstance(raw, dict) else {}, "min_box_px": min_box, "by_index": by_idx}


def evaluate_lane_labels(lane_gt, pred_by_frame, xm_per_pix):
    """Etiketli şerit noktalarına karşı tespit oranı ve kuş bakışı yatay hata (px / cm) hesaplar."""
    visible_frames = 0
    detected_frames = 0
    accurate_frames = 0
    all_errors_px = []
    frame_errors = []

    for fi, gt in sorted(lane_gt["by_index"].items()):
        if not gt["lane_visible"]:
            continue
        visible_frames += 1
        pred = pred_by_frame.get(fi)
        if pred is None or pred["fits"] is None or pred["status"] == "yok":
            frame_errors.append({"frame_index": fi, "detected": False, "mean_err_px": None})
            continue
        detected_frames += 1
        left_fit, right_fit = pred["fits"]
        pts_err = []
        for fit, pts in ((left_fit, gt["left_points"]), (right_fit, gt["right_points"])):
            for pt in pts:
                x_gt, y_gt = float(pt[0]), float(pt[1])
                x_pred = float(np.polyval(fit, y_gt))
                pts_err.append(abs(x_pred - x_gt))
        if pts_err:
            mean_e = float(np.mean(pts_err))
            all_errors_px.extend(pts_err)
            if mean_e <= LANE_ERROR_LIMIT_PX:
                accurate_frames += 1
            frame_errors.append({"frame_index": fi, "detected": True, "mean_err_px": round(mean_e, 2)})
        else:
            accurate_frames += 1
            frame_errors.append({"frame_index": fi, "detected": True, "mean_err_px": None})

    mean_err_px = float(np.mean(all_errors_px)) if all_errors_px else float("nan")
    median_err_px = float(np.median(all_errors_px)) if all_errors_px else float("nan")
    worst = sorted([f for f in frame_errors if not f["detected"] or (f["mean_err_px"] or 0) > LANE_ERROR_LIMIT_PX],
                   key=lambda f: (f["detected"], -(f["mean_err_px"] or 0)))[:10]
    return {
        "labeled_frames": len(lane_gt["by_index"]),
        "visible_frames": visible_frames,
        "detected_frames": detected_frames,
        "detection_rate_pct": round(100.0 * detected_frames / visible_frames, 2) if visible_frames else None,
        "within_20px_frames": accurate_frames,
        "within_20px_rate_pct": round(100.0 * accurate_frames / visible_frames, 2) if visible_frames else None,
        "mean_horiz_error_px": None if math.isnan(mean_err_px) else round(mean_err_px, 2),
        "median_horiz_error_px": None if math.isnan(median_err_px) else round(median_err_px, 2),
        "mean_horiz_error_cm": None if math.isnan(mean_err_px) else round(mean_err_px * xm_per_pix * 100.0, 2),
        "sample_failures": worst,
    }


def evaluate_obstacle_labels(obs_gt, pred_by_frame, iou_thresh=IOU_MATCH_THRESHOLD):
    """Etiketli engellere karşı 6-sınıf precision/recall/F1 ve 'kendi şeridimizde' doğruluğunu hesaplar."""
    min_w = float(obs_gt["min_box_px"].get("width", 20))
    min_h = float(obs_gt["min_box_px"].get("height", 25))

    def _run_matching(ignore_small_fp):
        tp = fp = fn = ignored_small = 0
        per_class = {c: {"tp": 0, "fp": 0, "fn": 0} for c in TARGET_CLASSES}
        own_lane_correct = own_lane_total = 0
        frame_own_lane_correct = 0
        total_frames = len(obs_gt["by_index"])
        fp_examples, fn_examples = [], []

        for fi, gts in sorted(obs_gt["by_index"].items()):
            pred = pred_by_frame.get(fi, {"obstacles": ()})
            preds = sorted(pred["obstacles"], key=lambda o: -float(o["confidence"]))
            matched_gt = set()

            any_gt_in_lane = any(bool(g["in_own_lane"]) for g in gts)
            any_pred_in_lane = any(o["status"] == "seritte" for o in preds)
            if any_gt_in_lane == any_pred_in_lane:
                frame_own_lane_correct += 1

            for p in preds:
                cls_name = str(p["class_name"])
                box = [float(v) for v in p["box"]]
                bw, bh = box[2] - box[0], box[3] - box[1]
                best_j, best_iou = -1, 0.0
                for j, g in enumerate(gts):
                    if j in matched_gt or str(g["class_name"]) != cls_name:
                        continue
                    iou = box_iou(box, g["bbox_xyxy"])
                    if iou >= iou_thresh and iou > best_iou:
                        best_j, best_iou = j, iou
                if best_j >= 0:
                    matched_gt.add(best_j)
                    tp += 1
                    if cls_name in per_class:
                        per_class[cls_name]["tp"] += 1
                    own_lane_total += 1
                    pred_in_lane = (p["status"] == "seritte")
                    if pred_in_lane == bool(gts[best_j]["in_own_lane"]):
                        own_lane_correct += 1
                else:
                    if ignore_small_fp and (bh < min_h or bw < min_w):
                        ignored_small += 1
                        continue
                    fp += 1
                    if cls_name in per_class:
                        per_class[cls_name]["fp"] += 1
                    if len(fp_examples) < 10:
                        fp_examples.append({
                            "frame_index": fi, "class_name": cls_name,
                            "conf": round(float(p["confidence"]), 3),
                            "wh": [round(bw, 1), round(bh, 1)],
                        })

            for j, g in enumerate(gts):
                if j not in matched_gt:
                    fn += 1
                    cls_name = str(g["class_name"])
                    if cls_name in per_class:
                        per_class[cls_name]["fn"] += 1
                    if len(fn_examples) < 10:
                        gb = g["bbox_xyxy"]
                        fn_examples.append({
                            "frame_index": fi, "class_name": cls_name,
                            "wh": [round(gb[2] - gb[0], 1), round(gb[3] - gb[1], 1)],
                            "in_own_lane": bool(g["in_own_lane"]),
                        })

        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_cls_summary = {}
        for c, st in per_class.items():
            if st["tp"] + st["fp"] + st["fn"] == 0:
                continue
            cp = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 1.0
            cr = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 1.0
            per_cls_summary[c] = {
                **st, "precision_pct": round(100.0 * cp, 2), "recall_pct": round(100.0 * cr, 2),
            }
        return {
            "tp": tp, "fp": fp, "fn": fn, "ignored_small_preds": ignored_small,
            "precision_pct": round(100.0 * prec, 2),
            "recall_pct": round(100.0 * rec, 2),
            "f1_pct": round(100.0 * f1, 2),
            "per_class": per_cls_summary,
            "own_lane_tp_accuracy_pct": round(100.0 * own_lane_correct / own_lane_total, 2) if own_lane_total else None,
            "own_lane_tp_matched": own_lane_total,
            "own_lane_frame_accuracy_pct": round(100.0 * frame_own_lane_correct / total_frames, 2) if total_frames else None,
            "sample_fp": fp_examples,
            "sample_fn": fn_examples,
        }

    return {
        "labeled_frames": len(obs_gt["by_index"]),
        "total_gt_objects": sum(len(v) for v in obs_gt["by_index"].values()),
        "iou_threshold": iou_thresh,
        "min_box_px": {"width": min_w, "height": min_h},
        "strict_all_preds": _run_matching(ignore_small_fp=False),
        "kitti_size_filtered": _run_matching(ignore_small_fp=True),
    }


def benchmark_fps(setup, device, max_frames=None, obstacles=True, track_obstacles=True,
                  temporal_filter=ana_hat.TEMPORAL_FILTER):
    """Belirli donanımda (GPU veya CPU) çevrimdışı kare işleme hızını (FPS) ölçer."""
    pipeline = ana_hat.LanePipeline(
        setup["calibration"], setup["perspective"], setup["scale"],
        obstacles=obstacles, yolo_device=device, track_obstacles=track_obstacles,
        temporal_filter=temporal_filter,
    )
    cap = cv2.VideoCapture(str(setup["video"]))
    if not cap.isOpened():
        raise OSError(f"Video açılamadı: {setup['video']}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt = 1.0 / video_fps
    timings = []
    try:
        idx = 0
        while max_frames is None or max_frames <= 0 or idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            pipeline.process_frame(frame, dt=dt)
            timings.append(time.perf_counter() - t0)
            idx += 1
    finally:
        cap.release()
    total_s = float(sum(timings))
    steady = timings[1:] if len(timings) > 1 else timings
    steady_ms = float(np.mean(steady) * 1000.0) if steady else float("nan")
    device_lbl = pipeline.m["5.1"].device_label(pipeline.args51.device) if obstacles else "CPU (yalnız şerit)"
    return {
        "device": device_lbl,
        "frames": len(timings),
        "total_s": round(total_s, 2),
        "overall_fps": round(len(timings) / total_s, 2) if total_s > 0 else 0.0,
        "steady_fps": round(1000.0 / steady_ms, 2) if steady_ms > 0 else 0.0,
        "steady_ms_per_frame": round(steady_ms, 2),
        "warmup_ms": round(timings[0] * 1000.0, 1) if timings else None,
    }


def evaluate_setup(setup, args):
    """Tek kurulum/video için tam ana hat değerlendirmesi + etiket metrikleri + GPU/CPU FPS."""
    cal_rms = read_calibration_rms(setup["calibration"])
    lane_gt = load_lane_labels(setup["lane_labels"])
    obs_gt = load_obstacle_labels(setup["obstacle_labels"])
    wanted_frames = set()
    if lane_gt is not None:
        wanted_frames |= set(lane_gt["by_index"].keys())
    if obs_gt is not None:
        wanted_frames |= set(obs_gt["by_index"].keys())

    pipeline = ana_hat.LanePipeline(
        setup["calibration"], setup["perspective"], setup["scale"],
        obstacles=True, yolo_device=args.device, track_obstacles=True,
        temporal_filter=args.temporal,
    )
    device_lbl = pipeline.m["5.1"].device_label(pipeline.args51.device)
    cap = cv2.VideoCapture(str(setup["video"]))
    if not cap.isOpened():
        raise OSError(f"Video açılamadı: {setup['video']}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt = 1.0 / video_fps

    timings = []
    results = []
    pred_by_frame = {}
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            _, res = pipeline.process_frame(frame, dt=dt)
            timings.append(time.perf_counter() - t0)
            results.append(res)
            if idx in wanted_frames:
                fits = res.lane_fits
                if fits is None and pipeline.history:
                    fits = (
                        np.mean([f[0] for f in pipeline.history], axis=0),
                        np.mean([f[1] for f in pipeline.history], axis=0),
                    )
                pred_by_frame[idx] = {
                    "status": res.status,
                    "fits": fits,
                    "obstacles": res.obstacles,
                }
            idx += 1
    finally:
        cap.release()

    n = len(results)
    statuses = Counter(r.status for r in results)
    searches = Counter(r.search for r in results if r.status == "olculdu")
    reject_reasons = Counter(r.reason.split(" (")[0].split(":")[0] for r in results if r.reason)
    measured = [r for r in results if r.offset is not None]

    # Yanal sapma kareler arası fark standart sapması (cm) — yalnız ardışık geçerli karelerde
    offset_diffs_m = []
    prev_off = None
    for r in results:
        cur_off = r.offset.offset_m if r.offset is not None else None
        if cur_off is not None and prev_off is not None:
            offset_diffs_m.append(cur_off - prev_off)
        prev_off = cur_off
    offset_diff_std_cm = float(np.std(offset_diffs_m) * 100.0) if offset_diffs_m else float("nan")
    offsets_cm = [r.offset.offset_m * 100.0 for r in measured]
    widths_m = [r.lane_width_m for r in measured if math.isfinite(r.lane_width_m)]
    curve_dirs = Counter(r.curve_direction for r in measured)
    curved_r = [r.radius_m for r in measured if r.curve_direction in ("sag", "sol") and math.isfinite(r.radius_m)]

    # Engel / takip / risk özeti
    nearest = [r.nearest_in_lane() for r in results]
    risks = Counter(o["risk"] for o in nearest if o is not None)
    tracked_ids = {o["track_id"] for r in results for o in r.obstacles if o.get("track_id", -1) >= 0}
    in_lane_ttcs = [o["ttc_s"] for o in nearest if o is not None and math.isfinite(o.get("ttc_s", float("nan")))]

    # GPU/Ana cihaz FPS
    total_s = float(sum(timings))
    steady = timings[1:] if len(timings) > 1 else timings
    steady_ms = float(np.mean(steady) * 1000.0) if steady else float("nan")
    primary_fps = {
        "device": device_lbl,
        "frames": n,
        "total_s": round(total_s, 2),
        "overall_fps": round(n / total_s, 2) if total_s > 0 else 0.0,
        "steady_fps": round(1000.0 / steady_ms, 2) if steady_ms > 0 else 0.0,
        "steady_ms_per_frame": round(steady_ms, 2),
        "warmup_ms": round(timings[0] * 1000.0, 1) if timings else None,
    }

    # CPU FPS kıyaslaması (ana cihaz GPU ise ayrıca ölçülür)
    cpu_fps = None
    if not args.skip_cpu:
        if pipeline.args51.device == "cpu":
            cpu_fps = primary_fps
        else:
            cpu_fps = benchmark_fps(setup, "cpu", max_frames=args.cpu_frames, obstacles=True,
                                    track_obstacles=True, temporal_filter=args.temporal)

    lane_eval = evaluate_lane_labels(lane_gt, pred_by_frame, pipeline.xm) if lane_gt is not None else None
    obs_eval = evaluate_obstacle_labels(obs_gt, pred_by_frame, iou_thresh=args.iou_match) if obs_gt is not None else None

    return {
        "setup": setup["name"],
        "video": setup["video"].name,
        "total_frames": n,
        "video_fps": round(video_fps, 2),
        "calibration_rms_px": None if math.isnan(cal_rms) else round(cal_rms, 4),
        "scale": {"xm_per_pix": round(pipeline.xm, 6), "ym_per_pix": round(pipeline.ym, 6)},
        "lane_full_video": {
            "measured_frames": statuses["olculdu"],
            "history_frames": statuses["gecmisten"],
            "none_frames": statuses["yok"],
            "available_rate_pct": round(100.0 * (statuses["olculdu"] + statuses["gecmisten"]) / n, 2) if n else 0.0,
            "measured_rate_pct": round(100.0 * statuses["olculdu"] / n, 2) if n else 0.0,
            "prior_search_frames": searches["onceki_polinom"],
            "sliding_window_frames": searches["kayan_pencere"],
            "offset_mean_cm": round(float(np.mean(offsets_cm)), 2) if offsets_cm else None,
            "offset_std_cm": round(float(np.std(offsets_cm)), 2) if offsets_cm else None,
            "offset_interframe_diff_std_cm": None if math.isnan(offset_diff_std_cm) else round(offset_diff_std_cm, 2),
            "lane_width_mean_m": round(float(np.mean(widths_m)), 3) if widths_m else None,
            "lane_width_std_m": round(float(np.std(widths_m)), 3) if widths_m else None,
            "curve_median_r_m": round(float(np.median(curved_r)), 1) if curved_r else None,
            "curve_directions": dict(curve_dirs),
            "reject_reasons": dict(reject_reasons),
        },
        "lane_validation": lane_eval,
        "obstacles_full_video": {
            "total_detections": sum(len(r.obstacles) for r in results),
            "unique_tracked_ids": len(tracked_ids),
            "in_lane_frames": sum(o is not None for o in nearest),
            "risk_frames": {"kirmizi": risks["kirmizi"], "sari": risks["sari"], "yesil": risks["yesil"]},
            "min_in_lane_ttc_s": round(min(in_lane_ttcs), 2) if in_lane_ttcs else None,
        },
        "obstacle_validation": obs_eval,
        "performance": {
            "primary": primary_fps,
            "cpu": cpu_fps,
        },
    }


def hardware_summary():
    """Rapor üst bilgisi için CPU / GPU donanım özetini okur."""
    cpu = platform.processor() or "?"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            cpu = next((line.split(":", 1)[1].strip() for line in fh if line.startswith("model name")), cpu)
    except OSError:
        pass
    gpu = "yok"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {"cpu": f"{cpu} (x{os.cpu_count()})", "gpu": gpu}


def build_markdown_report(report):
    """Ölçüm özetini final raporuna doğrudan aktarılabilir Türkçe Markdown tablolarına çevirir."""
    hw = report["hardware"]
    lines = [
        "# ADS V2 — Bileşen Bazlı Değerlendirme ve Çevrimdışı FPS Raporu",
        "",
        f"- **Donanım:** GPU `{hw['gpu']}` · CPU `{hw['cpu']}`",
        f"- **Zamansal şerit filtresi:** `{report.get('temporal_filter', 'ortalama')}` · **Eşleştirme IoU eşiği:** `{report['iou_match']}` · **Kuş bakışı yatay hata hedefi:** `≤ {LANE_ERROR_LIMIT_PX:g} px`",
        "",
        "## 1. Kalibrasyon, Şerit Tespiti, Sapma ve Eğrilik Özeti",
        "",
        "| Video / Kurulum | Kalibrasyon RMS (px) | Şerit Üretilen Oran (tam) | Etiketli Tespit Oranı | Yatay Hata (px / cm) | ΔSapma Std (cm) | Ort. Genişlik (m) | Ortanca Viraj R (m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["setups"]:
        lf = s["lane_full_video"]
        lv = s["lane_validation"]
        det_str = f"%{lv['detection_rate_pct']:.1f} (≤20px: %{lv['within_20px_rate_pct']:.1f})" if lv else "*etiket bekleniyor*"
        err_str = f"{lv['mean_horiz_error_px']:.1f} px ({lv['mean_horiz_error_cm']:.1f} cm)" if (lv and lv["mean_horiz_error_px"] is not None) else "*etiket bekleniyor*"
        rms_str = f"{s['calibration_rms_px']:.4f}" if s["calibration_rms_px"] is not None else "-"
        diff_str = f"{lf['offset_interframe_diff_std_cm']:.2f}" if lf["offset_interframe_diff_std_cm"] is not None else "-"
        w_str = f"{lf['lane_width_mean_m']:.2f} ± {lf['lane_width_std_m']:.2f}" if lf["lane_width_mean_m"] is not None else "-"
        r_str = f"{lf['curve_median_r_m']:.0f}" if lf["curve_median_r_m"] is not None else "düz"
        lines.append(
            f"| `{s['setup']}` ({s['total_frames']} kare) | {rms_str} | %{lf['available_rate_pct']:.1f} "
            f"(ölçülen %{lf['measured_rate_pct']:.1f}) | {det_str} | {err_str} | {diff_str} | {w_str} | {r_str} |"
        )

    lines += [
        "",
        "## 2. Engel Tespiti (YOLO 6 Sınıf), Takip ve 'Kendi Şeridimizde' Doğruluğu",
        "",
        "| Video / Kurulum | Etiketli GT | Precision (KITTI / Ham) | Recall | F1 | Kendi Şeridimizde Doğruluğu (TP / Kare) | Takip Edilen Tekil Nesne |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["setups"]:
        ov = s["obstacle_validation"]
        of = s["obstacles_full_video"]
        if ov:
            kf = ov["kitti_size_filtered"]
            st = ov["strict_all_preds"]
            tp_acc = f"%{kf['own_lane_tp_accuracy_pct']:.1f}" if kf["own_lane_tp_accuracy_pct"] is not None else "-"
            fr_acc = f"%{kf['own_lane_frame_accuracy_pct']:.1f}" if kf["own_lane_frame_accuracy_pct"] is not None else "-"
            lines.append(
                f"| `{s['setup']}` ({ov['labeled_frames']} kare) | {ov['total_gt_objects']} "
                f"(TP={kf['tp']}, FP={kf['fp']}, FN={kf['fn']}) | %{kf['precision_pct']:.1f} / %{st['precision_pct']:.1f} "
                f"| %{kf['recall_pct']:.1f} | %{kf['f1_pct']:.1f} | {tp_acc} / {fr_acc} | {of['unique_tracked_ids']} |"
            )
        else:
            lines.append(
                f"| `{s['setup']}` | *etiket bekleniyor* | - | - | - | - | {of['unique_tracked_ids']} |"
            )

    lines += [
        "",
        "## 3. Çevrimdışı İşlem Hızı (GPU ve CPU FPS — Engel + Takip Açık)",
        "",
        "| Video / Kurulum | GPU Kararlı FPS (ms/kare) | GPU Toplam FPS | CPU Kararlı FPS (ms/kare) | CPU Ölçüm Karesi |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in report["setups"]:
        gp = s["performance"]["primary"]
        cp = s["performance"]["cpu"]
        cpu_str = f"{cp['steady_fps']:.1f} FPS ({cp['steady_ms_per_frame']:.1f} ms)" if cp else "atlanmış"
        cpu_n = f"{cp['frames']} kare" if cp else "-"
        lines.append(
            f"| `{s['setup']}` | **{gp['steady_fps']:.1f} FPS** ({gp['steady_ms_per_frame']:.1f} ms) "
            f"| {gp['overall_fps']:.1f} FPS ({gp['frames']} kare) | {cpu_str} | {cpu_n} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ADS V2 bileşen bazlı değerlendirme ve çevrimdışı CPU/GPU FPS ölçüm betiği.")
    p.add_argument("--setups", nargs="+", default=None,
                   help="Değerlendirilecek kurulum adları (varsayılan: hazır tüm kurulumlar)")
    p.add_argument("--device", default="auto",
                   help="Ana değerlendirme cihazı: auto, cpu ya da GPU numarası (varsayılan: auto)")
    p.add_argument("--temporal", choices=("ortalama", "kalman"), default=ana_hat.TEMPORAL_FILTER,
                   help=f"Şerit zamansal yumuşatma filtresi (varsayılan: {ana_hat.TEMPORAL_FILTER})")
    p.add_argument("--cpu-frames", type=int, default=CPU_BENCH_FRAMES,
                   help=f"CPU FPS ölçümünde işlenecek kare sayısı; 0 tüm video (varsayılan: {CPU_BENCH_FRAMES})")
    p.add_argument("--skip-cpu", action="store_true", help="Ayrı CPU FPS ölçümünü atla")
    p.add_argument("--iou-match", type=float, default=IOU_MATCH_THRESHOLD,
                   help=f"YOLO kutu eşleştirme IoU eşiği (varsayılan: {IOU_MATCH_THRESHOLD})")
    p.add_argument("--out-dir", type=Path, default=OUTPUT_DIR,
                   help=f"Rapor çıktı klasörü (varsayılan: {OUTPUT_DIR})")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setups = discover_setups(args.setups)
    if not setups:
        print("HATA: Değerlendirilecek hazır kurulum/video bulunamadı.", file=sys.stderr)
        return 1
    results = []
    for setup in setups:
        print(f"=== Değerlendiriliyor: {setup['name']} ({setup['video'].name}) ===")
        res = evaluate_setup(setup, args)
        results.append(res)
        lf = res["lane_full_video"]
        gp = res["performance"]["primary"]
        cp = res["performance"]["cpu"]
        print(f"  Kalibrasyon RMS: {res['calibration_rms_px']} px | Şerit oranı: %{lf['available_rate_pct']} "
              f"(ölçülen %{lf['measured_rate_pct']}) | Δsapma std: {lf['offset_interframe_diff_std_cm']} cm")
        if res["lane_validation"]:
            lv = res["lane_validation"]
            print(f"  Şerit doğrulama ({lv['visible_frames']} kare): tespit %{lv['detection_rate_pct']} | "
                  f"yatay hata {lv['mean_horiz_error_px']} px ({lv['mean_horiz_error_cm']} cm)")
        else:
            print("  Şerit doğrulama: etiket dosyası henüz yok (*_serit_etiket.json)")
        if res["obstacle_validation"]:
            ov = res["obstacle_validation"]
            kf = ov["kitti_size_filtered"]
            st = ov["strict_all_preds"]
            print(f"  Engel doğrulama ({ov['labeled_frames']} kare, GT={ov['total_gt_objects']}): "
                  f"KITTI P=%{kf['precision_pct']} (ham %{st['precision_pct']}), R=%{kf['recall_pct']}, "
                  f"F1=%{kf['f1_pct']} | kendi şeridimizde TP %{kf['own_lane_tp_accuracy_pct']} / kare %{kf['own_lane_frame_accuracy_pct']}")
        print(f"  Hız: GPU kararlı {gp['steady_fps']} FPS ({gp['steady_ms_per_frame']} ms/kare)"
              + (f" | CPU kararlı {cp['steady_fps']} FPS ({cp['steady_ms_per_frame']} ms/kare)" if cp else ""))

    report = {
        "hardware": hardware_summary(),
        "temporal_filter": args.temporal,
        "iou_match": args.iou_match,
        "setups": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "degerlendirme_ozet.json"
    md_path = args.out_dir / "degerlendirme_raporu.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(build_markdown_report(report), encoding="utf-8")
    print(f"Rapor kaydedildi:\n  JSON: {json_path}\n  MD  : {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
