#!/usr/bin/env python3
"""
FP32 stage profiler: timing, power, temperature and CPU clock for every stage of the pipeline,
at a fixed 640x640 detector input.

Stages (one row per occurrence in stages.csv, one colour per group in the plots):

  group         stage            what runs
  idle          cooldown         wait until the CPU is below --cool-to (fair start for every thread count)
                idle_pre         nothing: idle baseline power/temperature
  startup       import           import numpy, onnxruntime, pillow
                load_detector    create the MegaDetector V6 ONNX session
                load_classifier  create the classifier ONNX session
                warmup           first detector + classifier inference (graph init, memory arena)
  per image:
  preprocess    decode           read + decode the JPEG
                letterbox        resize/pad to 640x640, HWC->CHW float tensor
  detector      detect           MegaDetector V6 forward pass
  postprocess   nms              confidence filter, NMS, boxes back to image pixels
  classifier    classify         crop + classifier forward pass, once per animal box
  output        draw             draw bounding boxes + labels
                encode           JPEG-encode the annotated image in memory (CPU)
  storage       write            write the JPEG to disk (storage-bound: SD card / USB stick)
  idle          idle_post        nothing: cool-down tail

A separate sampler process (started before any heavy import, so nothing in the inference process can
stall it) reads the sensors at --hz the whole time, on the same monotonic clock as the stage timestamps:
  Raspberry Pi 5 : power = sum of V x I over the PMIC rails (vcgencmd pmic_read_adc, SoC side, no USB
                   loads), VDD_CORE power, 5 V input voltage, cpu-thermal temperature, the real ARM
                   clock (vcgencmd measure_clock arm: firmware throttling is invisible to cpufreq),
                   vcgencmd get_throttled
  other Linux    : Intel RAPL package power if readable, a CPU thermal zone / coretemp, cpufreq
  everywhere     : CPU utilisation (/proc/stat) and the inference process's RSS
Before the runs, the libraries and models are read once so every thread count starts with a warm
file cache (the Pi boots from a USB stick; a cold library load can take tens of seconds).

Outputs in the run folder: run.log (what you see on screen), samples.csv, stages.csv, summary.json,
annotated/ (images with boxes), timeline.png + timeline_zoom.png (plot_profile.py).

Usage:
  python3 profile_run.py                       # threads 1, 2, 4 (each in a fresh process) + comparison plots
  python3 profile_run.py --threads 4           # one thread count
  python3 profile_run.py --threads 1 4 --reps 5 --cool-to 50
"""

import argparse
import csv
import io
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime

T0 = time.monotonic()  # run clock: every "t" in the logs is seconds since this point
SIZE = 640
HERE = os.path.dirname(os.path.abspath(__file__))

STAGE_GROUP = {
    "cooldown": "idle", "idle_pre": "idle", "idle_post": "idle",
    "import": "startup", "load_detector": "startup", "load_classifier": "startup", "warmup": "startup",
    "decode": "preprocess", "letterbox": "preprocess",
    "detect": "detector",
    "nms": "postprocess",
    "classify": "classifier",
    "draw": "output", "encode": "output", "write": "storage",
}
FRAME_STAGES = ["decode", "letterbox", "detect", "nms", "classify", "draw", "encode", "write"]
STARTUP_STAGES = ["import", "load_detector", "load_classifier", "warmup"]


def now():
    return time.monotonic() - T0


# ============================================================================
# Sensors
# ============================================================================
def _read(path):
    try:
        with open(path) as f:
            return f.read().strip().strip("\x00")
    except OSError:
        return None


def _cmd(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


PMIC_RE = re.compile(r"^\s*(\S+)_([AV]) (?:current|volt)\(\d+\)=([-\d.]+)", re.M)


class Sensors:
    def __init__(self, pid=None):
        self.pid = pid or os.getpid()
        self.board = _read("/proc/device-tree/model") or platform.node()
        self.is_pi = "Raspberry Pi" in self.board
        self.has_pmic = self.is_pi and "VDD_CORE" in _cmd("vcgencmd", "pmic_read_adc")
        self.has_throttle = self.is_pi and "throttled=" in _cmd("vcgencmd", "get_throttled")
        self.temp_path, self.temp_name = self._find_temp()
        f = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
        self.freq_path = f if _read(f) else None
        r = "/sys/class/powercap/intel-rapl:0/energy_uj"
        self.rapl_path = r if (_read(r) or "").isdigit() else None
        self.rapl_max = int(_read("/sys/class/powercap/intel-rapl:0/max_energy_range_uj") or 0) if self.rapl_path else 0
        self._rapl_prev = None
        self._stat_prev = self._cpu_times()
        self.power_source = ("Pi 5 PMIC: sum of V*I over SoC rails (excludes USB loads)" if self.has_pmic else
                             "Intel RAPL package (CPU only)" if self.rapl_path else None)

    @staticmethod
    def _find_temp():
        zones = []
        for z in sorted(os.listdir("/sys/class/thermal")) if os.path.isdir("/sys/class/thermal") else []:
            t = _read(f"/sys/class/thermal/{z}/type")
            if t and (_read(f"/sys/class/thermal/{z}/temp") or "").lstrip("-").isdigit():
                zones.append((z, t))
        for z, t in zones:
            if t in ("cpu-thermal", "x86_pkg_temp", "soc-thermal", "cpu_thermal"):
                return f"/sys/class/thermal/{z}/temp", t
        if os.path.isdir("/sys/class/hwmon"):
            for h in sorted(os.listdir("/sys/class/hwmon")):
                if _read(f"/sys/class/hwmon/{h}/name") in ("coretemp", "k10temp", "cpu_thermal"):
                    p = f"/sys/class/hwmon/{h}/temp1_input"
                    if _read(p):
                        return p, _read(f"/sys/class/hwmon/{h}/name")
        if zones:
            return f"/sys/class/thermal/{zones[0][0]}/temp", zones[0][1]
        return None, None

    @staticmethod
    def _cpu_times():
        line = (_read("/proc/stat") or "cpu 0 0 0 0").splitlines()[0].split()[1:]
        v = [int(x) for x in line]
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        return sum(v), idle

    def read(self):
        r = {}
        if self.has_pmic:
            vals = {}
            for name, kind, val in PMIC_RE.findall(_cmd("vcgencmd", "pmic_read_adc")):
                vals.setdefault(name, {})[kind] = float(val)
            r["power_w"] = sum(d["A"] * d["V"] for d in vals.values() if "A" in d and "V" in d)
            core = vals.get("VDD_CORE", {})
            r["core_w"] = core.get("A", 0) * core.get("V", 0) if core else None
            r["in_5v_v"] = vals.get("EXT5V", {}).get("V")
        elif self.rapl_path:
            e, t = int(_read(self.rapl_path)), time.monotonic()
            if self._rapl_prev:
                de = e - self._rapl_prev[0]
                if de < 0:
                    de += self.rapl_max
                r["power_w"] = de / 1e6 / (t - self._rapl_prev[1])
            self._rapl_prev = (e, t)
        if self.temp_path:
            v = _read(self.temp_path)
            r["temp_c"] = int(v) / 1000 if v and v.lstrip("-").isdigit() else None
        if self.is_pi:
            m = re.search(r"=(\d+)", _cmd("vcgencmd", "measure_clock", "arm"))
            r["freq_mhz"] = int(m.group(1)) / 1e6 if m else None
        elif self.freq_path:
            v = _read(self.freq_path)
            r["freq_mhz"] = int(v) / 1000 if v and v.isdigit() else None
        tot, idle = self._cpu_times()
        dt, di = tot - self._stat_prev[0], idle - self._stat_prev[1]
        r["cpu_pct"] = 100 * (1 - di / dt) if dt > 0 else None
        self._stat_prev = (tot, idle)
        for line in (_read(f"/proc/{self.pid}/status") or "").splitlines():
            if line.startswith("VmRSS"):
                r["rss_mb"] = int(line.split()[1]) / 1024
        if self.has_throttle:
            m = re.search(r"0x([0-9a-fA-F]+)", _cmd("vcgencmd", "get_throttled"))
            r["throttled"] = int(m.group(1), 16) if m else None
        return r

    def info(self):
        cpu = None
        for line in (_read("/proc/cpuinfo") or "").splitlines():
            if line.lower().startswith(("model name", "hardware")):
                cpu = line.split(":", 1)[1].strip()
                break
        mem = next((int(l.split()[1]) for l in (_read("/proc/meminfo") or "").splitlines()
                    if l.startswith("MemTotal")), None)
        return {
            "board": self.board, "cpu": cpu or platform.machine(), "arch": platform.machine(),
            "cores": os.cpu_count(), "ram_gb": round(mem / 1048576, 1) if mem else None,
            "os": platform.platform(), "python": platform.python_version(),
            "governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "power_source": self.power_source or "none on this platform",
            "temp_source": self.temp_name or "none on this platform",
        }


SAMPLE_COLS = ["t", "power_w", "core_w", "in_5v_v", "temp_c", "freq_mhz", "cpu_pct", "rss_mb", "throttled"]


def sampler_main(pid, t0, hz, out):
    """Runs in its own process: sample until the profiled process exits or we get SIGTERM."""
    import signal
    halt = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: halt.set())
    sensors = Sensors(pid)
    period = 1.0 / hz
    with open(out, "w", buffering=1) as fh:
        fh.write(",".join(SAMPLE_COLS) + "\n")
        nxt = time.monotonic()
        while not halt.is_set() and os.path.exists(f"/proc/{pid}"):
            a = time.monotonic()
            r = sensors.read()
            r["t"] = (a + time.monotonic()) / 2 - t0  # PMIC read takes ~20 ms on the Pi: stamp its midpoint
            fh.write(",".join("" if r.get(c) is None else (str(r[c]) if c != "t" else f"{r[c]:.4f}")
                              for c in SAMPLE_COLS) + "\n")
            nxt += period
            if nxt < time.monotonic():  # fell behind: skip, never burst to catch up
                nxt = time.monotonic() + period
            halt.wait(max(0.0, nxt - time.monotonic()))


class Sampler:
    """Starts the sampler process and reads its CSV as it grows."""

    def __init__(self, hz, path):
        self.hz, self.path, self.rows, self._pos = hz, path, [], 0
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--sample-pid", str(os.getpid()),
                                      "--sample-t0", repr(T0), "--hz", str(self.hz), "--sample-out", self.path])
        for _ in range(100):  # wait for the first sample so the idle baseline is covered from its start
            if self.refresh():
                break
            time.sleep(0.05)

    def refresh(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path) as fh:
            fh.seek(self._pos)
            chunk = fh.read()
        if "\n" not in chunk:
            return self.rows
        chunk = chunk[:chunk.rindex("\n") + 1]
        self._pos += len(chunk)
        for line in chunk.splitlines():
            if line.startswith("t,"):
                continue
            vals = line.split(",")
            r = {c: (float(v) if v else None) for c, v in zip(SAMPLE_COLS, vals)}
            if r.get("throttled") is not None:
                r["throttled"] = int(r["throttled"])
            self.rows.append(r)
        return self.rows

    def stop(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        self.refresh()

    def latest(self):
        return self.refresh()[-1] if self.refresh() else {}


def tag_stages(rows, events):
    """Label each sample with the stage that was running at its timestamp."""
    evs = sorted(events, key=lambda e: e["t0"])
    k = 0
    for r in rows:
        while k < len(evs) and evs[k]["t1"] < r["t"]:
            k += 1
        r["stage"] = evs[k]["stage"] if k < len(evs) and evs[k]["t0"] <= r["t"] <= evs[k]["t1"] else "between"


# ============================================================================
# Stage bookkeeping + live log
# ============================================================================
class Log:
    def __init__(self, path):
        self.f = open(path, "w", buffering=1)

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")


def _fmt(v, f, unit, width):
    return f"{format(v, f)}{unit}".rjust(width) if v is not None else "-".rjust(width)


class Profiler:
    def __init__(self, sampler, log):
        self.sampler, self.log = sampler, log
        self.events = []

    def window(self, t0, t1):
        all_rows = self.sampler.refresh()
        rows = [r for r in all_rows if t0 <= r["t"] <= t1]
        approx = not rows
        if approx:  # stage shorter than the sample period: use the nearest sample
            rows = [min(all_rows, key=lambda r: abs(r["t"] - (t0 + t1) / 2))] if all_rows else []
        mean = lambda k: (sum(r[k] for r in rows if r.get(k) is not None) /  # noqa: E731
                          max(1, sum(r.get(k) is not None for r in rows))) if any(r.get(k) is not None for r in rows) else None
        return {k: mean(k) for k in ("power_w", "temp_c", "freq_mhz", "cpu_pct")}, approx

    @contextmanager
    def stage(self, name, image="", rep=0, indent=2):
        t0 = now()
        info = {}
        try:
            yield info
        finally:
            t1 = now()
            ev = {"stage": name, "group": STAGE_GROUP[name], "image": image, "rep": rep,
                  "t0": round(t0, 4), "t1": round(t1, 4), "ms": round((t1 - t0) * 1e3, 2)}
            ev.update({k: v for k, v in info.items() if k != "note"})
            self.events.append(ev)
            w, approx = self.window(t0, t1)
            dur = f"{(t1 - t0):8.2f} s " if t1 - t0 >= 10 else f"{(t1 - t0) * 1e3:8.1f} ms"
            p = _fmt(w["power_w"], ".2f", " W", 8)
            self.log(f"[{t1:8.2f} s]{' ' * indent}{name:<16s}{dur}  {('~' if approx else ' ')}{p}"
                     f"{_fmt(w['temp_c'], '.1f', ' C', 9)}{_fmt(w['freq_mhz'], '.0f', ' MHz', 10)}"
                     f"{_fmt(w['cpu_pct'], '.0f', ' %cpu', 10)}   {info.get('note', '')}")


# ============================================================================
# Summary maths
# ============================================================================
def integrate(ts, ps, a, b):
    """Energy (J) over [a, b] from the sampled power, linearly interpolated (trapezoid)."""
    import numpy as np
    x = np.concatenate([[a], ts[(ts > a) & (ts < b)], [b]])
    y = np.interp(x, ts, ps)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(y, x))


def summarise(events, rows, idle_w):
    import numpy as np
    pr = [(r["t"], r["power_w"]) for r in rows if r.get("power_w") is not None]
    have_p = len(pr) >= 2
    ts, ps = (np.array([p[0] for p in pr]), np.array([p[1] for p in pr])) if have_p else (None, None)
    for ev in events:
        if have_p:
            ev["energy_j"] = round(integrate(ts, ps, ev["t0"], ev["t1"]), 4)
            dur = max(ev["t1"] - ev["t0"], 1e-9)
            ev["avg_w"] = round(ev["energy_j"] / dur, 3)
            ev["energy_above_idle_j"] = round(ev["energy_j"] - (idle_w or 0) * dur, 4) if idle_w else None
        win = [r for r in rows if ev["t0"] <= r["t"] <= ev["t1"]]
        temps = [r["temp_c"] for r in win if r.get("temp_c") is not None]
        ev["temp_max_c"] = max(temps) if temps else None

    per_stage = {}
    for name in STAGE_GROUP:
        evs = [e for e in events if e["stage"] == name]
        if not evs:
            continue
        ms = np.array([e["ms"] for e in evs])
        s = {"group": STAGE_GROUP[name], "n": len(evs), "mean_ms": ms.mean(), "p50_ms": np.percentile(ms, 50),
             "p90_ms": np.percentile(ms, 90), "max_ms": ms.max(), "total_s": ms.sum() / 1e3}
        if have_p:
            e = np.array([x["energy_j"] for x in evs])
            s.update({"avg_w": e.sum() / max(ms.sum() / 1e3, 1e-9), "energy_j_each": e.mean(),
                      "above_idle_w": (e.sum() / max(ms.sum() / 1e3, 1e-9) - idle_w) if idle_w else None})
        tm = [x["temp_max_c"] for x in evs if x["temp_max_c"] is not None]
        s["temp_max_c"] = max(tm) if tm else None
        per_stage[name] = s
    return per_stage


# ============================================================================
# One run (one thread count)
# ============================================================================
def collect_images(paths):
    exts = (".jpg", ".jpeg", ".png")
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(exts))
        else:
            out.append(p)
    return out


def run_one(a):
    os.makedirs(a.run_dir, exist_ok=True)
    os.makedirs(os.path.join(a.run_dir, "annotated"), exist_ok=True)
    log = Log(os.path.join(a.run_dir, "run.log"))
    sensors = Sensors()
    info = sensors.info()
    sampler = Sampler(a.hz, os.path.join(a.run_dir, "samples_raw.csv"))
    prof = Profiler(sampler, log)
    images = collect_images(a.inputs)
    if not images:
        sys.exit("no images found")

    bar = "=" * 96
    log(bar)
    log(f" FP32 PROFILE   {info['board']}   detector input {SIZE}x{SIZE}   {a.threads} thread(s)   "
        f"{datetime.now():%Y-%m-%d %H:%M:%S}")
    log(bar)
    for k, v in info.items():
        log(f"   {k:13s} {v}")
    log(f"   {'images':13s} {len(images)} x {a.reps} reps: " + ", ".join(os.path.basename(i) for i in images))
    log(f"   {'sampling':13s} {a.hz:g} Hz   ('~' = stage shorter than one sample period: nearest sample shown)")
    log(bar)
    log(f"{'[   t     ]':12s}  {'stage':<16s}{'duration':>11s}  {'power':>9s}{'temp':>9s}{'clock':>10s}{'cpu':>10s}   notes")
    sampler.start()

    # ---- cool-down: same starting temperature for every thread count -------------------------
    if a.cool_to and sensors.temp_path:
        with prof.stage("cooldown") as inf:
            t_start = time.monotonic()
            while True:
                tc = int(_read(sensors.temp_path)) / 1000
                if tc <= a.cool_to or time.monotonic() - t_start > a.cool_timeout:
                    break
                time.sleep(1)
            inf["note"] = (f"reached {tc:.1f} C (target {a.cool_to:g} C)" if tc <= a.cool_to else
                           f"TIMEOUT at {tc:.1f} C (target {a.cool_to:g} C)")

    with prof.stage("idle_pre") as inf:
        time.sleep(a.idle)
        inf["note"] = "idle baseline"
    thr0 = sampler.latest().get("throttled")

    # ---- startup ----------------------------------------------------------------------------
    log("--- startup " + "-" * 84)
    with prof.stage("import") as inf:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        import sparrow_infer as si
        inf["note"] = f"onnxruntime {ort.__version__}, numpy {np.__version__}"

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    prov = ["CPUExecutionProvider"]
    with prof.stage("load_detector") as inf:
        det = ort.InferenceSession(a.det_model, so, providers=prov)
        det_in = det.get_inputs()[0].name
        inf["note"] = f"{os.path.basename(a.det_model)} ({os.path.getsize(a.det_model) / 1e6:.0f} MB)"
    clf = None
    if not a.no_classify:
        with prof.stage("load_classifier") as inf:
            clf = ort.InferenceSession(si.CLF_MODEL, so, providers=prov)
            clf_in = clf.get_inputs()[0].name
            with open(si.CLF_LABELS) as fh:
                labels = {int(k): v for k, v in json.load(fh).items()}
            inf["note"] = f"{os.path.basename(si.CLF_MODEL)} ({os.path.getsize(si.CLF_MODEL) / 1e6:.0f} MB)"
    with prof.stage("warmup") as inf:
        det.run(None, {det_in: np.zeros((1, 3, SIZE, SIZE), dtype=np.float32)})
        if clf is not None:
            clf.run(None, {clf_in: np.zeros((1, 3, 224, 224), dtype=np.float32)})
        si.draw(Image.new("RGB", (64, 64)), [{"bbox": [1, 1, 30, 30], "detector_class": "animal",
                                              "label": "animal", "conf": 1.0}])
        inf["note"] = "first detector + classifier inference on blank tensors, first draw (font load)"

    # ---- per image --------------------------------------------------------------------------
    detections = {}
    for rep in range(1, a.reps + 1):
        for k, path in enumerate(images, 1):
            name = os.path.basename(path)
            log(f"--- rep {rep}/{a.reps}  image {k}/{len(images)}  {name} " + "-" * max(0, 70 - len(name)))
            with prof.stage("decode", name, rep, 4) as inf:
                img = Image.open(path).convert("RGB")
                inf["note"] = f"{img.width}x{img.height}"
            with prof.stage("letterbox", name, rep, 4) as inf:
                x = si.letterbox(img, SIZE)
                inf["note"] = f"-> {SIZE}x{SIZE}"
            with prof.stage("detect", name, rep, 4) as inf:
                raw = det.run(None, {det_in: x})[0]
            with prof.stage("nms", name, rep, 4) as inf:
                boxes = si.postprocess(raw, a.det_thres, a.iou)
                boxes[:, :4] = si.scale_boxes(boxes[:, :4], *img.size, size=SIZE)
                inf["note"] = ", ".join(f"{si.MD_CLASSES.get(int(c), c)} {cf:.2f}" for *_, cf, c in boxes) or "no boxes"
                inf["n_boxes"] = len(boxes)
            results = []
            for x1, y1, x2, y2, cf, c in boxes:
                results.append({"bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                                "detector_class": si.MD_CLASSES.get(int(c), str(int(c))),
                                "detector_conf": round(float(cf), 4),
                                "label": si.MD_CLASSES.get(int(c), str(int(c))), "conf": round(float(cf), 4)})
            animals = [r for r in results if r["detector_class"] == "animal"]
            if clf is not None and animals:
                with prof.stage("classify", name, rep, 4) as inf:
                    for r in animals:
                        crop = si.preprocess_crop(img.crop(tuple(r["bbox"])), "pytorch-wildlife")
                        p = si.softmax(clf.run(None, {clf_in: crop})[0][0].astype(np.float32))
                        top = int(p.argmax())
                        r["species_top1"] = [labels[top], round(float(p[top]), 4)]
                    inf["note"] = f"{len(animals)} crop(s): " + ", ".join(
                        f"{r['species_top1'][0]} {r['species_top1'][1]:.2f}" for r in animals)
            with prof.stage("draw", name, rep, 4) as inf:
                out = si.draw(img, results)
            with prof.stage("encode", name, rep, 4) as inf:
                buf = io.BytesIO()
                out.save(buf, format="JPEG", quality=90)
                inf["note"] = f"{buf.tell() / 1024:.0f} KB"
            with prof.stage("write", name, rep, 4) as inf:
                with open(os.path.join(a.run_dir, "annotated", name), "wb") as fh:
                    fh.write(buf.getbuffer())
            detections[name] = {"size": [img.width, img.height], "results": results}

    log("--- tail " + "-" * 87)
    with prof.stage("idle_post") as inf:
        time.sleep(a.idle)
        inf["note"] = "idle tail"
    sampler.stop()
    tag_stages(sampler.rows, prof.events)

    # ---- write data -------------------------------------------------------------------------
    rows = sampler.rows
    cols = ["t", "stage"] + SAMPLE_COLS[1:]
    with open(os.path.join(a.run_dir, "samples.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([("" if r.get(c) is None else (f"0x{r[c]:x}" if c == "throttled" else
                        round(r[c], 4) if isinstance(r[c], float) else r[c])) for c in cols])

    os.remove(sampler.path)  # superseded by samples.csv (same data + stage column)

    idle_rows = [r["power_w"] for r in rows if r["stage"] == "idle_pre" and r.get("power_w") is not None]
    idle_w = sum(idle_rows) / len(idle_rows) if idle_rows else None
    per_stage = summarise(prof.events, rows, idle_w)
    ev_cols = ["stage", "group", "image", "rep", "t0", "t1", "ms", "avg_w", "energy_j", "energy_above_idle_j",
               "temp_max_c", "n_boxes"]
    with open(os.path.join(a.run_dir, "stages.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ev_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(prof.events)

    # Per-frame totals (one frame = decode .. save of one image)
    frames = {}
    for e in prof.events:
        if e["stage"] in FRAME_STAGES:
            f = frames.setdefault((e["rep"], e["image"]), {"ms": 0.0, "j": 0.0})
            f["ms"] += e["ms"]
            f["j"] += e.get("energy_j") or 0
    frame_ms = [f["ms"] for f in frames.values()]
    frame_j = [f["j"] for f in frames.values()]
    startup_s = sum(per_stage[s]["total_s"] for s in STARTUP_STAGES if s in per_stage)
    startup_j = sum(per_stage[s].get("energy_j_each", 0) * per_stage[s]["n"] for s in STARTUP_STAGES if s in per_stage)
    mean_frame_s = sum(frame_ms) / len(frame_ms) / 1e3
    mean_frame_j = sum(frame_j) / len(frame_j) if idle_w is not None else None

    temps = [r["temp_c"] for r in rows if r.get("temp_c") is not None]
    base_t = [r["temp_c"] for r in rows if r.get("stage") == "idle_pre" and r.get("temp_c") is not None]
    det_ev = [e for e in prof.events if e["stage"] == "detect"]
    k = min(5, len(det_ev) // 2) or 1
    trend = {"first_ms": sum(e["ms"] for e in det_ev[:k]) / k, "last_ms": sum(e["ms"] for e in det_ev[-k:]) / k,
             "first_temp_c": det_ev[0].get("temp_max_c"), "last_temp_c": det_ev[-1].get("temp_max_c"), "n": k}
    trend["change_pct"] = 100 * (trend["last_ms"] / trend["first_ms"] - 1)
    thr = [r["throttled"] for r in rows if r.get("throttled") is not None]
    thr_now = 0
    for v in thr:
        thr_now |= v & 0xF
    summary = {
        "system": info, "threads": a.threads, "input": SIZE, "hz": a.hz, "reps": a.reps,
        "images": [os.path.basename(i) for i in images], "det_model": os.path.basename(a.det_model),
        "idle_power_w": idle_w, "temp_start_c": (sum(base_t) / len(base_t)) if base_t else (temps[0] if temps else None), "temp_max_c": max(temps) if temps else None,
        "throttled_start": f"0x{thr0:x}" if thr0 is not None else None,
        "throttled_during_run": f"0x{thr_now:x}" if thr else None,
        "valid": (thr_now == 0) if thr else None,
        "per_stage": per_stage,
        "per_frame": {"mean_ms": mean_frame_s * 1e3, "max_ms": max(frame_ms), "mean_energy_j": mean_frame_j},
        "startup": {"s": startup_s, "energy_j": startup_j if idle_w is not None else None},
        "event_5_frames": {"s": startup_s + 5 * mean_frame_s,
                           "energy_j": (startup_j + 5 * mean_frame_j) if mean_frame_j is not None else None},
        "peak_rss_mb": max((r.get("rss_mb") or 0) for r in rows),
        "detect_trend": trend,
        "detections_last_rep": detections,
    }
    with open(os.path.join(a.run_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)

    # ---- printed summary ----------------------------------------------------------------------
    log()
    log(bar)
    log(f" SUMMARY  {a.threads} thread(s)   idle {_fmt(idle_w, '.2f', ' W', 0)}   "
        f"temp {_fmt(summary['temp_start_c'], '.1f', ' C', 0)} -> max {_fmt(summary['temp_max_c'], '.1f', ' C', 0)}   "
        f"peak RSS {summary['peak_rss_mb']:.0f} MB")
    log(bar)
    log(f"  {'stage':<16s}{'n':>4s}{'mean ms':>10s}{'p90 ms':>10s}{'max ms':>10s}{'avg W':>8s}{'+idle W':>9s}"
        f"{'J each':>9s}{'max C':>8s}")
    for name, s in per_stage.items():
        log(f"  {name:<16s}{s['n']:4d}{s['mean_ms']:10.1f}{s['p90_ms']:10.1f}{s['max_ms']:10.1f}"
            f"{_fmt(s.get('avg_w'), '.2f', '', 8)}{_fmt(s.get('above_idle_w'), '+.2f', '', 9)}"
            f"{_fmt(s.get('energy_j_each'), '.3f', '', 9)}{_fmt(s.get('temp_max_c'), '.1f', '', 8)}")
    log("-" * 96)
    log(f"  one frame (decode..write)   {mean_frame_s * 1e3:8.0f} ms   {_fmt(mean_frame_j, '.2f', ' J', 0)}")
    log(f"  startup (import..warmup)    {startup_s:8.2f} s    {_fmt(startup_j if idle_w is not None else None, '.2f', ' J', 0)}")
    ev = summary["event_5_frames"]
    log(f"  cold event, 5-frame burst   {ev['s']:8.2f} s    {_fmt(ev['energy_j'], '.2f', ' J', 0)}   "
        f"({100 * ev['s'] / 60:.0f}% of the 60 s alert budget)")
    log(f"  detector cool vs hot         first {k}: {trend['first_ms']:.0f} ms, last {k}: {trend['last_ms']:.0f} ms "
        f"({trend['change_pct']:+.1f}%)")
    if thr:
        verdict = "OK, never throttled" if thr_now == 0 else "THROTTLED during run -> timings pessimistic"
        log(f"  throttling                  start 0x{thr0:x}, during run 0x{thr_now:x}: {verdict}")
    log(f"  power source                {info['power_source']}")
    log(f"  files                       {a.run_dir}")

    try:
        import plot_profile
        for p in plot_profile.plot_run(a.run_dir):
            log(f"  plot                        {p}")
    except ImportError as e:
        log(f"  (no plots: {e}; pip install -r requirements-profile.txt)")
    return summary


# ============================================================================
# Several thread counts: one fresh process each, then comparison plots
# ============================================================================
def warm_file_cache(model_paths):
    """Read the Python libraries and models once, so no run pays a cold disk read inside a stage."""
    import importlib.util
    t, n = time.monotonic(), 0
    roots = [os.path.dirname(importlib.util.find_spec(m).origin) for m in ("numpy", "onnxruntime", "PIL")
             if importlib.util.find_spec(m)]
    files = [os.path.join(d, f) for r in roots for d, _, fs in os.walk(r) for f in fs] + list(model_paths)
    for f in files:
        try:
            with open(f, "rb") as fh:
                while chunk := fh.read(1 << 22):
                    n += len(chunk)
        except OSError:
            pass
    print(f"warmed file cache: {n / 1e6:.0f} MB in {time.monotonic() - t:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", default=[os.path.join(HERE, "test_images")], help="images / folders")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4], help="onnxruntime intra-op threads")
    ap.add_argument("--reps", type=int, default=3, help="passes over the image set")
    ap.add_argument("--hz", type=float, default=5.0, help="sensor sample rate (Pi PMIC read takes ~20 ms)")
    ap.add_argument("--idle", type=float, default=5.0, help="idle seconds before and after (baseline power)")
    ap.add_argument("--cool-to", type=float, default=55.0, help="wait until CPU temp <= this before starting (0 = off)")
    ap.add_argument("--cool-timeout", type=float, default=600.0, help="give up waiting after this many seconds")
    ap.add_argument("--det-model", default=os.path.join(HERE, "models", "megadetectorv6.onnx"),
                    help="detector ONNX (FP32 by default)")
    ap.add_argument("--no-classify", action="store_true", help="skip the classifier stage")
    ap.add_argument("--det-thres", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"), help="parent folder for results")
    ap.add_argument("--run-dir", help=argparse.SUPPRESS)  # set by the parent for each child process
    ap.add_argument("--sample-pid", type=int, help=argparse.SUPPRESS)  # sampler-process mode
    ap.add_argument("--sample-t0", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--sample-out", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.sample_pid:
        sampler_main(a.sample_pid, a.sample_t0, a.hz, a.sample_out)
        return
    a.inputs = [os.path.abspath(p) for p in a.inputs]

    if a.run_dir:  # child: exactly one thread count
        a.threads = a.threads[0]
        run_one(a)
        return

    host = platform.node() or "host"
    session = os.path.join(a.out, f"{datetime.now():%Y%m%d-%H%M%S}_{host}_fp32_{SIZE}")
    os.makedirs(session, exist_ok=True)
    print(f"session folder: {session}", flush=True)
    warm_file_cache([a.det_model, os.path.join(HERE, "models", "ai4g_amazon_v2.onnx")])
    passthru = ["--reps", str(a.reps), "--hz", str(a.hz), "--idle", str(a.idle), "--cool-to", str(a.cool_to),
                "--cool-timeout", str(a.cool_timeout), "--det-model", a.det_model,
                "--det-thres", str(a.det_thres), "--iou", str(a.iou)] + (["--no-classify"] if a.no_classify else [])
    for th in a.threads:
        rd = os.path.join(session, f"t{th}")
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), *a.inputs, "--threads", str(th),
                              "--run-dir", rd, *passthru], cwd=HERE)
        if rc:
            sys.exit(f"run with {th} thread(s) failed (exit {rc})")
    try:
        import plot_profile
        for p in plot_profile.compare(session):
            print(f"comparison: {p}", flush=True)
    except ImportError as e:
        print(f"(no comparison plots: {e})", flush=True)
    print(f"done: {session}", flush=True)


if __name__ == "__main__":
    main()
