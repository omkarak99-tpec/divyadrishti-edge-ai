#!/usr/bin/env python3
"""
Timing benchmark for the DivyaDrishti edge-AI pipeline (MegaDetector V6 + optional classifier).

Prints the numbers the requirements doc asks for before a processor is chosen (AI-05, Appendix A-B):
  1. System info (CPU, cores, RAM, onnxruntime, Pi model, temperature, throttling)
  2. Cold start  : library import, model load per model, first (warm-up) inference
                   -> this is the "wake time" of a power-gated AI domain
  3. Steady state: per-stage latency (JPEG decode, letterbox, detector, NMS, classifier)
                   mean / p50 / p90 / max, swept over input sizes (AI-03: 320..640) and thread counts
  4. Peak memory (RSS)
  5. Event budget: a cold-wake burst event (CAP-02: 3-5 frames) vs the 60 s alert budget (CAP-08),
                   and energy per event if you pass the measured board power (--power-w)

Usage:
  python3 bench.py test_images
  python3 bench.py test_images --sizes 640 480 320 --threads 4 1 --runs 20
  python3 bench.py test_images --power-w 6.5 --burst 5 --json bench.json
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

T_START = time.perf_counter()
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from PIL import Image  # noqa: E402

import sparrow_infer as si  # noqa: E402

T_IMPORT = time.perf_counter() - T_START

ALERT_BUDGET_S = 60.0  # CAP-08
BATTERY_WH = 50.0  # §8 reference pack, 45-55 Wh


# ----------------------------------------------------------------------------
# System info
# ----------------------------------------------------------------------------
def _read(path):
    try:
        with open(path) as f:
            return f.read().strip().strip("\x00")
    except OSError:
        return None


def _cmd(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def system_info():
    cpu = None
    cpuinfo = _read("/proc/cpuinfo") or ""
    for line in cpuinfo.splitlines():
        if line.lower().startswith(("model name", "hardware")):
            cpu = line.split(":", 1)[1].strip()
            break
    if not cpu:
        cpu = _cmd("lscpu") and next((l.split(":", 1)[1].strip() for l in _cmd("lscpu").splitlines()
                                       if l.startswith("Model name")), None)
    mem_kb = None
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith("MemTotal"):
            mem_kb = int(line.split()[1])
    temp = _read("/sys/class/thermal/thermal_zone0/temp")
    return {
        "board": _read("/proc/device-tree/model") or platform.node(),
        "cpu": cpu or platform.processor() or platform.machine(),
        "arch": platform.machine(),
        "cores": os.cpu_count(),
        "ram_gb": round(mem_kb / 1048576, 1) if mem_kb else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "cpu_temp_c": round(int(temp) / 1000, 1) if temp and temp.isdigit() else None,
        "throttled": _cmd("vcgencmd", "get_throttled"),  # Raspberry Pi only; 0x0 = never throttled
    }


def peak_rss_mb():
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024 if sys.platform != "darwin" else kb / 1048576
    except ImportError:  # Windows
        return None


# ----------------------------------------------------------------------------
# Timing helpers
# ----------------------------------------------------------------------------
def stats(xs):
    a = np.asarray(xs, dtype=np.float64) * 1e3
    if not a.size:
        return None
    return {"mean": a.mean(), "p50": np.percentile(a, 50), "p90": np.percentile(a, 90),
            "min": a.min(), "max": a.max(), "n": int(a.size)}


def fmt(s):
    if s is None:
        return "      -"
    return f'{s["mean"]:8.1f} {s["p50"]:8.1f} {s["p90"]:8.1f} {s["max"]:8.1f}'


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t = time.perf_counter()
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return s, time.perf_counter() - t


# ----------------------------------------------------------------------------
# One configuration (input size x threads)
# ----------------------------------------------------------------------------
def run_config(files, size, threads, a, det_model):
    det, t_load_det = session(det_model, threads)
    det_in = det.get_inputs()[0].name
    clf = clf_in = None
    t_load_clf = 0.0
    if not a.no_classify:
        clf, t_load_clf = session(si.CLF_MODEL, threads)
        clf_in = clf.get_inputs()[0].name

    # Cold first inference (graph init / memory arena allocation happens here)
    img0 = Image.open(files[0]).convert("RGB")
    x0 = si.letterbox(img0, size)
    t = time.perf_counter()
    det.run(None, {det_in: x0})
    t_first_det = time.perf_counter() - t
    t_first_clf = 0.0
    if clf is not None:
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        t = time.perf_counter()
        clf.run(None, {clf_in: dummy})
        t_first_clf = time.perf_counter() - t

    for _ in range(a.warmup):
        det.run(None, {det_in: x0})

    T = {k: [] for k in ("decode", "letterbox", "detector", "nms", "classifier_per_crop", "frame_total")}
    n_det = {}
    for r in range(a.runs):
        f = files[r % len(files)]
        t0 = time.perf_counter()
        img = Image.open(f).convert("RGB")
        t1 = time.perf_counter()
        x = si.letterbox(img, size)
        t2 = time.perf_counter()
        raw = det.run(None, {det_in: x})[0]
        t3 = time.perf_counter()
        boxes = si.postprocess(raw, a.det_thres, a.iou)
        boxes[:, :4] = si.scale_boxes(boxes[:, :4], *img.size, size=size)
        t4 = time.perf_counter()
        if clf is not None:
            for x1, y1, x2, y2, _, c in boxes:
                if int(c) == 0:
                    tc = time.perf_counter()
                    crop = si.preprocess_crop(img.crop((x1, y1, x2, y2)), a.clf_preproc)
                    clf.run(None, {clf_in: crop})
                    T["classifier_per_crop"].append(time.perf_counter() - tc)
        t5 = time.perf_counter()
        T["decode"].append(t1 - t0)
        T["letterbox"].append(t2 - t1)
        T["detector"].append(t3 - t2)
        T["nms"].append(t4 - t3)
        T["frame_total"].append(t5 - t0)
        n_det[os.path.basename(f)] = [si.MD_CLASSES.get(int(c), str(int(c))) for *_, c in boxes]

    # Classifier timing even when no animal was found (synthetic crop) so the number is always reported
    clf_synthetic = clf is not None and not T["classifier_per_crop"]
    if clf_synthetic:
        crop = si.preprocess_crop(img0.crop((0, 0, 224, 224)), a.clf_preproc)
        for _ in range(max(3, a.runs // 2)):
            tc = time.perf_counter()
            clf.run(None, {clf_in: crop})
            T["classifier_per_crop"].append(time.perf_counter() - tc)

    return {
        "model": os.path.basename(det_model), "size": size, "threads": threads,
        "load_s": {"detector": t_load_det, "classifier": t_load_clf},
        "first_inference_s": {"detector": t_first_det, "classifier": t_first_clf},
        "stages_ms": {k: stats(v) for k, v in T.items()},
        "detections": n_det,
        "clf_synthetic": clf_synthetic,  # True: no animal found, frame_total excludes the classifier
    }


# ----------------------------------------------------------------------------
# Event budget
# ----------------------------------------------------------------------------
def event_budget(cfg, burst, power_w):
    st = cfg["stages_ms"]
    frame = st["frame_total"]["mean"] / 1e3
    if cfg["clf_synthetic"]:  # assume one animal per frame needs classifying
        frame += st["classifier_per_crop"]["mean"] / 1e3
    steady_frame_with_clf = frame
    cold = (T_IMPORT + sum(cfg["load_s"].values()) + sum(cfg["first_inference_s"].values()))
    cold_event = cold + steady_frame_with_clf * burst
    warm_event = steady_frame_with_clf * burst
    out = {"cold_wake_overhead_s": cold, "steady_frame_s": steady_frame_with_clf,
           "cold_event_s": cold_event, "warm_event_s": warm_event,
           "alert_budget_s": ALERT_BUDGET_S, "budget_used_pct": 100 * cold_event / ALERT_BUDGET_S}
    if power_w:
        e = power_w * cold_event
        out.update({"power_w": power_w, "energy_per_event_j": e, "energy_per_event_mwh": e / 3.6,
                    "events_per_battery": BATTERY_WH * 3600 / e})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--sizes", type=int, nargs="+", default=[640, 480, 320],
                    help="detector input sizes, multiples of 32 (AI-03: 320..640)")
    ap.add_argument("--threads", type=int, nargs="+", default=[os.cpu_count()], help="ONNXRuntime thread counts")
    ap.add_argument("--runs", type=int, default=20, help="timed frames per configuration")
    ap.add_argument("--warmup", type=int, default=3, help="untimed runs after the first inference")
    ap.add_argument("--burst", type=int, default=5, help="frames per event (CAP-02: 3-5)")
    ap.add_argument("--power-w", type=float, help="measured board power during inference, W (for energy/event)")
    ap.add_argument("--no-classify", action="store_true", help="detector only")
    ap.add_argument("--clf-preproc", choices=["pytorch-wildlife", "sparrow"], default="pytorch-wildlife")
    ap.add_argument("--det-thres", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--det-model", nargs="+", default=[si.DET_MODEL],
                    help="one or more detector ONNX files to compare, e.g. models/megadetectorv6*.onnx")
    ap.add_argument("--json", help="also write all numbers to this JSON file")
    a = ap.parse_args()

    files = si.collect(a.inputs)
    if not files:
        sys.exit("no images found")
    bad = [s for s in a.sizes if s % 32]
    if bad:
        sys.exit(f"sizes must be multiples of 32: {bad}")

    info = system_info()
    print("=" * 78)
    print("SYSTEM")
    print("=" * 78)
    for k, v in info.items():
        print(f"  {k:12s} {v}")
    for m in (*a.det_model, si.CLF_MODEL):
        if os.path.exists(m):
            print(f"  {'model':12s} {os.path.basename(m)}  {os.path.getsize(m) / 1e6:.1f} MB")
    print(f"  {'images':12s} {len(files)} file(s), {a.runs} timed frames/config, {a.warmup} warm-up")
    print(f"  {'import':12s} {T_IMPORT * 1e3:.0f} ms  (python libs: numpy, onnxruntime, pillow)")

    results = []
    configs = [(dm, th, size) for dm in a.det_model for th in a.threads for size in a.sizes]
    for dm, th, size in configs:
        cfg = run_config(files, size, th, a, dm)
        cfg["event"] = event_budget(cfg, a.burst, a.power_w)
        results.append(cfg)
        print()
        print("=" * 78)
        print(f"{os.path.basename(dm)}   INPUT {size}x{size}   THREADS {th}")
        print("=" * 78)
        print(f"  cold start  load det {cfg['load_s']['detector'] * 1e3:7.0f} ms   "
              f"load clf {cfg['load_s']['classifier'] * 1e3:7.0f} ms")
        print(f"              1st det  {cfg['first_inference_s']['detector'] * 1e3:7.0f} ms   "
              f"1st clf  {cfg['first_inference_s']['classifier'] * 1e3:7.0f} ms")
        print(f"  {'stage (ms)':22s} {'mean':>8s} {'p50':>8s} {'p90':>8s} {'max':>8s}")
        for k, s in cfg["stages_ms"].items():
            if k == "classifier_per_crop" and a.no_classify:
                continue
            print(f"  {k:22s} {fmt(s)}")
        fps = 1e3 / cfg["stages_ms"]["frame_total"]["mean"]
        print(f"  throughput             {fps:8.2f} frames/s (steady state)")
        found = sorted({c for v in cfg["detections"].values() for c in v})
        print(f"  detections             {found or 'none'}  (sanity check that smaller inputs still detect)")

    print()
    print("=" * 78)
    print(f"EVENT BUDGET  (cold wake + {a.burst}-frame burst, classifier included; CAP-08 = {ALERT_BUDGET_S:.0f} s)")
    print("=" * 78)
    hdr = f"  {'model':28s} {'size':>5s} {'thr':>4s} {'wake s':>8s} {'frame ms':>9s} {'event s':>8s} {'% budget':>9s}"
    if a.power_w:
        hdr += f" {'J/event':>8s} {'events/50Wh':>12s}"
    print(hdr)
    for cfg in results:
        e = cfg["event"]
        line = (f"  {cfg['model'][:28]:28s} {cfg['size']:5d} {cfg['threads']:4d} {e['cold_wake_overhead_s']:8.2f} "
                f"{e['steady_frame_s'] * 1e3:9.0f} {e['cold_event_s']:8.2f} {e['budget_used_pct']:8.1f}%")
        if a.power_w:
            line += f" {e['energy_per_event_j']:8.1f} {e['events_per_battery']:12.0f}"
        print(line)
    if not a.power_w:
        print("  (pass --power-w <measured W> for energy per event; measure at the supply, not a guess)")
    rss = peak_rss_mb()
    print(f"\n  peak RSS memory: {rss:.0f} MB" if rss else "\n  peak RSS memory: n/a on this OS")
    end_temp = system_info()
    if end_temp["cpu_temp_c"] is not None:
        print(f"  CPU temp: {info['cpu_temp_c']} -> {end_temp['cpu_temp_c']} C   throttled: {end_temp['throttled']}")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"system": info, "import_s": T_IMPORT, "peak_rss_mb": rss, "configs": results},
                      fh, indent=2, default=float)
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
