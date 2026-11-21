#!/usr/bin/env python3
"""
Plots for profile_run.py output (needs matplotlib: pip install -r requirements-profile.txt).

  plot_run(run_dir)  -> timeline.png       power, temperature and CPU clock vs time, stages shaded
                        timeline_zoom.png  the same for one frame, every stage labelled
  compare(session)   -> compare_power_temp.png  power and temperature vs time, one line per thread count
                        compare_frame.png       where one frame's time and energy go, per thread count
                        compare_summary.md      the numbers behind the plots, as a table

Usage:
  python3 plot_profile.py runs/<session>            # every t*/ run inside + the comparison
  python3 plot_profile.py runs/<session>/t4          # one run
"""

import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Reference categorical palette, slots 1-6 in their validated order (stage groups in pipeline order);
# idle is a neutral, not a series colour. Lines are ink: colour carries stage identity only.
GROUPS = ["idle", "startup", "preprocess", "detector", "postprocess", "classifier", "output", "storage"]
GROUP_COLOR = {"idle": "#d6d5d0", "startup": "#2a78d6", "preprocess": "#eb6834", "detector": "#1baf7a",
               "postprocess": "#eda100", "classifier": "#e87ba4", "output": "#008300",
               "storage": "#6250d6"}
GROUP_LABEL = {"idle": "idle / cool-down", "startup": "startup (import, load, warm-up)",
               "preprocess": "decode + letterbox", "detector": "detector (MegaDetector V6)",
               "postprocess": "NMS", "classifier": "classifier", "output": "draw + JPEG encode",
               "storage": "write to disk"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # thread counts, fixed order
INK, INK2, GRID, SURFACE, CRITICAL = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#d03b3b"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_run(run_dir):
    with open(os.path.join(run_dir, "samples.csv")) as fh:
        samples = list(csv.DictReader(fh))
    for r in samples:
        for k in ("t", "power_w", "core_w", "temp_c", "freq_mhz", "cpu_pct", "rss_mb"):
            r[k] = _num(r.get(k))
        thr = r.get("throttled") or ""
        r["throttled"] = int(thr, 16) if thr.startswith("0x") else None
    with open(os.path.join(run_dir, "stages.csv")) as fh:
        stages = list(csv.DictReader(fh))
    for s in stages:
        for k in ("t0", "t1", "ms", "avg_w", "energy_j"):
            s[k] = _num(s.get(k))
    with open(os.path.join(run_dir, "summary.json")) as fh:
        summary = json.load(fh)
    return samples, stages, summary


def _series(samples, key, t_from=None, t_to=None):
    pts = [(r["t"], r[key]) for r in samples if r.get(key) is not None
           and (t_from is None or r["t"] >= t_from) and (t_to is None or r["t"] <= t_to)]
    return [p[0] for p in pts], [p[1] for p in pts]


def _shade(ax, stages, t_from=None, t_to=None, alpha=0.28):
    for s in stages:
        if t_to is not None and s["t0"] > t_to or t_from is not None and s["t1"] < t_from:
            continue
        ax.axvspan(s["t0"], s["t1"], color=GROUP_COLOR[s["group"]], alpha=alpha, lw=0)


def _throttle_marks(ax, samples, y):
    t = [r["t"] for r in samples if r.get("throttled") is not None and r["throttled"] & 0xF]
    if t:
        ax.plot(t, [y] * len(t), "|", color=CRITICAL, ms=8, mew=1.5)
        ax.annotate("throttling active", (t[0], y), xytext=(4, 4), textcoords="offset points",
                    color=CRITICAL, fontsize=8)


def _panels(samples):
    """Which panels have data on this platform: (key, y label, unit)."""
    want = [("power_w", "Power (W)", "W"), ("temp_c", "Temperature (°C)", "°C"), ("freq_mhz", "CPU clock (MHz)", "MHz")]
    return [p for p in want if any(r.get(p[0]) is not None for r in samples)]


def _legend(fig, groups_present):
    handles = [Patch(color=GROUP_COLOR[g], alpha=0.6, label=GROUP_LABEL[g]) for g in GROUPS if g in groups_present]
    fig.legend(handles=handles, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.955), fontsize=8,
               handlelength=1.2, columnspacing=1.4, labelcolor=INK2)


def plot_run(run_dir):
    samples, stages, summ = load_run(run_dir)
    panels = _panels(samples)
    if not panels:
        return []
    out = []
    sysinfo = summ["system"]
    title = (f"FP32 · {summ['input']}×{summ['input']} · {summ['threads']} thread(s) · {sysinfo['board']}")
    pf = summ["per_frame"]
    sub = (f"frame {pf['mean_ms']:.0f} ms" + (f", {pf['mean_energy_j']:.2f} J" if pf.get("mean_energy_j") else "") +
           (f" · idle {summ['idle_power_w']:.2f} W" if summ.get("idle_power_w") else "") +
           (f" · {summ['temp_start_c']:.1f} → {summ['temp_max_c']:.1f} °C" if summ.get("temp_max_c") else "") +
           (f" · throttling {summ['throttled_during_run']}" if summ.get("throttled_during_run") else "") +
           f" · power: {sysinfo['power_source']}")

    # ---- full timeline ----
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 2.5 * len(panels) + 1.4), sharex=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (key, label, unit) in zip(axes, panels):
        _shade(ax, stages)
        t, y = _series(samples, key)
        ax.plot(t, y, color=INK, lw=1.2)
        ax.set_ylabel(label)
        if key == "power_w" and summ.get("idle_power_w"):
            ax.axhline(summ["idle_power_w"], color=INK2, lw=0.8, ls="--")
            ax.annotate(f"idle {summ['idle_power_w']:.2f} W", (t[0], summ["idle_power_w"]), xytext=(2, 3),
                        textcoords="offset points", color=INK2, fontsize=8)
        if key == "temp_c":
            if "Raspberry Pi" in sysinfo["board"]:
                ax.axhline(80, color=CRITICAL, lw=0.8, ls=":")
                ax.annotate("80 °C soft throttle limit", (t[0], 80), xytext=(2, -11), textcoords="offset points",
                            color=CRITICAL, fontsize=8)
            _throttle_marks(ax, samples, max(y))
    # start at the idle baseline: a long cool-down would squash the run (it stays in samples.csv)
    t_pre = next((s["t0"] for s in stages if s["stage"] == "idle_pre"), None)
    if t_pre is not None:
        t_end = max(s["t1"] for s in stages)
        axes[-1].set_xlim(t_pre - 0.5, t_end + 0.5)
        for ax, (key, _, _) in zip(axes, panels):
            _, y = _series(samples, key, t_pre - 0.5, t_end + 0.5)
            if y:
                span = (max(y) - min(y)) or 1
                ax.set_ylim(min(y) - 0.08 * span, max(y) + 0.12 * span)
    axes[-1].set_xlabel("time since start (s)")
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.965, sub, fontsize=8, color=INK2)
    _legend(fig, {s["group"] for s in stages})
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    p = os.path.join(run_dir, "timeline.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)

    # ---- zoom on one frame (middle rep, first image) ----
    reps = sorted({int(s["rep"]) for s in stages if s["rep"] not in ("", "0")})
    if reps:
        rep = reps[len(reps) // 2]
        first = next(s for s in stages if s["rep"] == str(rep) and s["stage"] == "decode")
        frame = [s for s in stages if s["rep"] == str(rep) and s["image"] == first["image"]]
        a, b = min(s["t0"] for s in frame), max(s["t1"] for s in frame)
        pad = 0.15 * (b - a)
        lo, hi = a - pad, b + pad
        zp = [p_ for p_ in panels if p_[0] in ("power_w", "temp_c")] or panels[:1]
        fig, axes = plt.subplots(len(zp) + 1, 1, figsize=(13, 2.4 * len(zp) + 2.2), sharex=True,
                                 gridspec_kw={"height_ratios": [3] * len(zp) + [1.4]})
        for ax, (key, label, unit) in zip(axes, zp):
            _shade(ax, stages, lo, hi, alpha=0.3)
            t, y = _series(samples, key, lo, hi)
            ax.plot(t, y, color=INK, lw=1.4, marker="o", ms=4)
            ax.set_ylabel(label)
        strip = axes[-1]
        strip.set_ylim(0, 1)
        strip.set_yticks([])
        strip.grid(False)
        for k, s in enumerate(frame):
            strip.broken_barh([(s["t0"], s["t1"] - s["t0"])], (0.15, 0.7), color=GROUP_COLOR[s["group"]])
            w = s["t1"] - s["t0"]
            txt = f"{s['stage']}\n{s['ms']:.0f} ms" if s["ms"] >= 1 else f"{s['stage']}\n{s['ms']:.1f} ms"
            if w > 0.08 * (hi - lo):
                strip.text(s["t0"] + w / 2, 0.5, txt, ha="center", va="center", fontsize=8, color=INK)
            else:  # too narrow: label above, staggered so neighbours don't collide
                strip.annotate(txt, (s["t0"] + w / 2, 0.85), xytext=(0, 6 + 22 * (k % 3)),
                               textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK2,
                               arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.5})
        strip.set_xlim(lo, hi)
        strip.set_xlabel("time since start (s)")
        fsum = sum(s["ms"] for s in frame)
        fe = sum(s["energy_j"] or 0 for s in frame)
        fig.suptitle(f"One frame: {first['image']} (rep {rep}) · {summ['threads']} thread(s) · "
                     f"{fsum:.0f} ms" + (f", {fe:.2f} J" if fe else ""),
                     x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold", color=INK)
        fig.text(0.01, 0.955, "dots = sensor samples; stages shorter than one sample period fall between dots",
                 fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        p = os.path.join(run_dir, "timeline_zoom.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p)
    return out


def compare(session):
    runs = []
    for d in sorted(glob.glob(os.path.join(session, "t*")), key=lambda d: int(os.path.basename(d)[1:] or 0)):
        if os.path.exists(os.path.join(d, "summary.json")):
            runs.append((d, *load_run(d)))
    if not runs:
        return []
    out = []

    # ---- power + temperature vs time, one line per thread count, t=0 at the idle baseline ----
    keys = [k for k in (("power_w", "Power (W)"), ("temp_c", "Temperature (°C)"))
            if any(r.get(k[0]) is not None for _, s, _, _ in runs for r in s)]
    if keys:
        fig, axes = plt.subplots(len(keys), 1, figsize=(13, 3.2 * len(keys) + 1), sharex=True)
        axes = [axes] if len(keys) == 1 else list(axes)
        for i, (d, samples, stages, summ) in enumerate(runs):
            t_start = next((s["t0"] for s in stages if s["stage"] == "idle_pre"), 0)
            for ax, (key, label) in zip(axes, keys):
                t, y = _series(samples, key, t_start)
                t = [x - t_start for x in t]
                lab = f"{summ['threads']} thread{'s' if summ['threads'] > 1 else ''}"
                ax.plot(t, y, color=SERIES[i % len(SERIES)], lw=1.4, label=lab)
                if t:
                    ax.annotate(lab, (t[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                                va="center", fontsize=8, color=INK2)
                ax.set_ylabel(label)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("time since idle baseline started (s)")
        s0 = runs[0][3]
        fig.suptitle(f"FP32 · {s0['input']}×{s0['input']} · power and temperature vs time · {s0['system']['board']}",
                     x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold", color=INK)
        fig.text(0.01, 0.955, "each run: 5 s idle, startup, then all images x reps, then 5 s idle · "
                 f"power: {s0['system']['power_source']}", fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        p = os.path.join(session, "compare_power_temp.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p)

    # ---- where one frame's time and energy go ----
    frame_stages = ["decode", "letterbox", "detect", "nms", "classify", "draw", "encode", "write"]
    stage_group = {"decode": "preprocess", "letterbox": "preprocess", "detect": "detector", "nms": "postprocess",
                   "classify": "classifier", "draw": "output", "encode": "output", "write": "storage"}
    have_e = all(r[3]["per_frame"].get("mean_energy_j") for r in runs)
    metrics = [("mean_ms", "Time per frame (ms)", 1.0)] + ([("energy", "Energy per frame (J)", 1.0)] if have_e else [])
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 1.1 * len(runs) + 1.8))
    axes = [axes] if len(metrics) == 1 else list(axes)
    for ax, (metric, label, _) in zip(axes, metrics):
        ylabels = []
        for i, (d, samples, stages, summ) in enumerate(runs):
            ps = summ["per_stage"]
            n_frames = ps["decode"]["n"]
            left = 0.0
            for st in frame_stages:
                if st not in ps:
                    continue
                # per-frame share: classify may run on only some frames, so spread its total over all frames
                v = (ps[st]["mean_ms"] * ps[st]["n"] / n_frames if metric == "mean_ms"
                     else ps[st].get("energy_j_each", 0) * ps[st]["n"] / n_frames)
                ax.barh(i, v, left=left, height=0.6, color=GROUP_COLOR[stage_group[st]],
                        edgecolor=SURFACE, linewidth=2)
                left += v
            unit = "ms" if metric == "mean_ms" else "J"
            ax.text(left, i, f"  {left:.0f} {unit}" if unit == "ms" else f"  {left:.2f} {unit}",
                    va="center", fontsize=9, color=INK)
            ylabels.append(f"{summ['threads']} thread{'s' if summ['threads'] > 1 else ''}")
        ax.set_yticks(range(len(runs)), ylabels)
        ax.invert_yaxis()
        ax.set_title(label)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.15)
    present = {stage_group[s] for s in frame_stages if s in runs[0][3]["per_stage"]}
    handles = [Patch(color=GROUP_COLOR[g], label=GROUP_LABEL[g]) for g in GROUPS if g in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, labelcolor=INK2,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Where one frame goes (decode → write), FP32 640×640", x=0.01, y=0.99, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    p = os.path.join(session, "compare_frame.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)

    # ---- table view ----
    names = [n for n in ["import", "load_detector", "load_classifier", "warmup", *frame_stages]
             if any(n in r[3]["per_stage"] for r in runs)]
    hdr = "| stage | " + " | ".join(f"{r[3]['threads']}T ms | {r[3]['threads']}T W | {r[3]['threads']}T J"
                                     for r in runs) + " |"
    lines = [f"# FP32 {runs[0][3]['input']}x{runs[0][3]['input']} on {runs[0][3]['system']['board']}", "",
             "Mean per occurrence. W = average power during the stage, J = energy per occurrence "
             f"({runs[0][3]['system']['power_source']}).", "", hdr,
             "|" + "---|" * (1 + 3 * len(runs))]
    f = lambda v, fmt: format(v, fmt) if v is not None else "-"  # noqa: E731
    for n in names:
        cells = []
        for r in runs:
            s = r[3]["per_stage"].get(n)
            cells += [f(s and s["mean_ms"], ".1f"), f(s and s.get("avg_w"), ".2f"), f(s and s.get("energy_j_each"), ".3f")]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "| per run | " + " | ".join(f"{r[3]['threads']} thread(s)" for r in runs) + " |",
              "|---|" + "---|" * len(runs)]
    rows = [
        ("frame (decode..write), ms", lambda s: f(s["per_frame"]["mean_ms"], ".0f")),
        ("frame energy, J", lambda s: f(s["per_frame"].get("mean_energy_j"), ".2f")),
        ("startup, s", lambda s: f(s["startup"]["s"], ".2f")),
        ("cold event (startup + 5 frames), s", lambda s: f(s["event_5_frames"]["s"], ".2f")),
        ("cold event energy, J", lambda s: f(s["event_5_frames"].get("energy_j"), ".1f")),
        ("idle power, W", lambda s: f(s.get("idle_power_w"), ".2f")),
        ("temperature start -> max, °C", lambda s: f"{f(s.get('temp_start_c'), '.1f')} -> {f(s.get('temp_max_c'), '.1f')}"),
        ("detector first 5 -> last 5 frames, ms", lambda s: (f"{s['detect_trend']['first_ms']:.0f} -> "
         f"{s['detect_trend']['last_ms']:.0f} ({s['detect_trend']['change_pct']:+.1f}%)") if s.get("detect_trend") else "-"),
        ("throttled during run", lambda s: s.get("throttled_during_run") or "-"),
        ("peak RSS, MB", lambda s: f(s.get("peak_rss_mb"), ".0f")),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(r[3]) for r in runs) + " |")
    p = os.path.join(session, "compare_summary.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    out.append(p)
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = sys.argv[1]
    if os.path.exists(os.path.join(d, "summary.json")):
        paths = plot_run(d)
    else:
        paths = [p for r in sorted(glob.glob(os.path.join(d, "t*"))) for p in plot_run(r)] + compare(d)
    print("\n".join(paths))


if __name__ == "__main__":
    main()
