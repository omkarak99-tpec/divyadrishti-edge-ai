# divyadrishti-edge-ai — camera-trap inference on Linux and Raspberry Pi

The camera-trap AI from [microsoft/SPARROW](https://github.com/microsoft/SPARROW), stripped down to
**two ONNX models + one script**, plus a timing benchmark for the DivyaDrishti processor decision.
Needs only `onnxruntime`, `numpy`, `pillow`. No torch, Docker, SPARROW server, access key or hardware ID.

```
image ──► letterbox 640×640 ──► MegaDetector V6 (YOLOv9c) ──► NMS ──► animal / person / vehicle boxes
                                                                         │ animal
                                                                         ▼
                                              crop ──► 224×224 ──► AI4G Amazon classifier (ResNet, 36 genera)
```

## Contents

| File | What it is |
|---|---|
| `sparrow_infer.py` | Standalone pipeline (numpy ports of SPARROW `inference.py` + `utils/detection_utils.py`) |
| `bench.py` | Timing benchmark: cold start, per-stage latency, input-size and thread sweep, memory, event budget |
| `fetch_models.sh` | Downloads both models from Zenodo and checks SHA-256 (models are not in git) |
| `setup.sh` | One-time setup on Ubuntu or Raspberry Pi OS: `.venv`, deps, models, smoke test |
| `quantize.py` | Builds an INT8 detector (onnxruntime static QDQ quantization, Detect head kept FP32) |
| `compare.py` | Agreement check of any detector against FP32: matched boxes, IoU, confidence shift |
| `requirements-quant.txt` | Extra deps for `quantize.py` only (`onnx`, `sympy`) |
| `profile_run.py` | **FP32 stage profiler at 640×640**: per-stage timing, power, temperature, CPU clock; 1/2/4 threads |
| `plot_profile.py` | Power and temperature vs time plots (stages shaded), per-frame breakdown, summary table |
| `requirements-profile.txt` | Extra dep for the plots (`matplotlib`) |
| `profiles/` | Committed profiler results (logs, CSVs, plots) |
| `models/ai4g_amazon_v2_labels.json` | 36 classifier class names |
| `test_images/` | 7 camera-trap frames: 4 daytime squirrels (PytorchWildlife demo) + 3 night shots (2 leopards, 1 sambar); sources and expected results in `test_images/README.md` |

Models (downloaded by `fetch_models.sh`):

| File | Source | Size | I/O |
|---|---|---|---|
| `models/megadetectorv6.onnx` | `MDV6b-yolov9c.onnx`, Zenodo 14661733 | 101 MB | `images [1,3,H,W]` (dynamic) → `[1,7,N]` (cx, cy, w, h + 3 class scores) |
| `models/ai4g_amazon_v2.onnx` | `AI4GAmazonClassificationV2.onnx`, Zenodo 15041754 | 94 MB | `[1,3,224,224]` → `[1,36]` logits |

---

## Step 1 — Run on Linux (Ubuntu x86-64)

Clone into the **Linux filesystem** (`~`), not `/mnt/c/...` under WSL: model load from the Windows
drive is 5–10× slower and pollutes the cold-start numbers.

```bash
git clone https://github.com/omkarak99-tpec/divyadrishti-edge-ai.git ~/divyadrishti-edge-ai
cd ~/divyadrishti-edge-ai
bash setup.sh                      # venv + deps + ~195 MB of models + smoke test
```

Timing first:

```bash
.venv/bin/python bench.py test_images                                   # 640/480/320, all cores
.venv/bin/python bench.py test_images --threads 1 2 4 --sizes 640 320   # thread sweep
.venv/bin/python bench.py test_images --no-classify --json bench_linux.json
```

Then inference:

```bash
.venv/bin/python sparrow_infer.py test_images --out results          # annotated JPEGs + results.json
.venv/bin/python sparrow_infer.py /path/to/photos --no-classify      # detector only
```

On a laptop, plug in AC power and set the performance power profile, or the numbers will swing by 2×.

## Step 2 — Run on Raspberry Pi 5 (Raspberry Pi OS 64-bit)

Either clone on the Pi directly (same commands as above), or push from the Linux machine:

```bash
# from Linux; replace <user>@<pi-ip>
rsync -a --exclude .venv --exclude results ~/divyadrishti-edge-ai/ <user>@<pi-ip>:~/divyadrishti-edge-ai/
ssh <user>@<pi-ip> 'cd ~/divyadrishti-edge-ai && bash setup.sh'
```

On the Pi:

```bash
cd ~/divyadrishti-edge-ai
vcgencmd get_throttled                         # want 0x0 before you start
.venv/bin/python bench.py test_images --threads 4 1 --sizes 640 480 320 --json bench_pi5.json
.venv/bin/python sparrow_infer.py test_images --out results
```

For real numbers on the Pi: use the active cooler (the benchmark prints CPU temperature and the
throttle flag; anything other than `0x0` invalidates the run), use a 5 V / 5 A supply, and run
`sudo cpupower frequency-set -g performance` (or `echo performance | sudo tee
/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`). To get energy per event, measure the board's
input power with a USB-C power meter during the benchmark and pass it: `--power-w 7.2`.

## FP32 stage profile: timing, power, temperature (`profile_run.py`)

Runs the full FP32 pipeline at a **fixed 640×640** detector input and records every stage while a
separate sampler process logs power, temperature, CPU clock, CPU load and memory at 5 Hz.

| Group | Stage | What runs |
|---|---|---|
| idle | `cooldown` | wait until the CPU is at or below `--cool-to` (same start temperature for every thread count) |
| idle | `idle_pre` / `idle_post` | nothing: idle baseline before, cool-down tail after |
| startup | `import` | import numpy, onnxruntime, pillow |
| startup | `load_detector` / `load_classifier` | create the ONNX sessions |
| startup | `warmup` | first detector + classifier inference, first draw (all one-time costs) |
| per image | `decode` | read + decode the JPEG |
| per image | `letterbox` | resize/pad to 640×640, to a float tensor |
| per image | `detect` | MegaDetector V6 forward pass |
| per image | `nms` | confidence filter, NMS, boxes back to image pixels |
| per image | `classify` | crop + classifier, once per animal box |
| per image | `draw` | draw boxes + labels |
| per image | `encode` | JPEG-encode the annotated image in memory (CPU) |
| storage | `write` | write the JPEG to disk: storage-bound, so SD card / USB stick latency shows up here only |

What gets measured:

| | Raspberry Pi 5 | Other Linux |
|---|---|---|
| Power | PMIC: Σ V×I over the SoC rails (`vcgencmd pmic_read_adc`); excludes USB loads and the 5 V regulator loss | Intel RAPL package power, if readable |
| Temperature | `cpu-thermal` | CPU thermal zone / coretemp |
| Clock | real ARM clock, `vcgencmd measure_clock arm` (cpufreq does not see firmware throttling) | cpufreq |
| Also | throttle flags, CPU %, RSS | CPU %, RSS |

WSL has none of these sensors, so run the profiler on the Pi or on native Linux.

### Run it

```bash
cd ~/divyadrishti-edge-ai
.venv/bin/pip install -r requirements-profile.txt          # matplotlib, once

# 1, 2 and 4 threads, one after the other (default), each in a fresh process:
.venv/bin/python profile_run.py

# a single thread count:
.venv/bin/python profile_run.py --threads 1
.venv/bin/python profile_run.py --threads 2
.venv/bin/python profile_run.py --threads 4

# any combination:
.venv/bin/python profile_run.py --threads 1 4
.venv/bin/python profile_run.py --threads 4 2 1 --reps 5      # more passes over the images
.venv/bin/python profile_run.py --threads 2 --cool-to 50       # start each run at <= 50 C
.venv/bin/python profile_run.py --threads 4 --no-classify      # detector only
.venv/bin/python profile_run.py --threads 1 2 4 /path/to/my/images

# redraw the plots for an existing run:
.venv/bin/python plot_profile.py runs/<session>
```

Each invocation creates `runs/<date-time>_<host>_fp32_640/`:

| File | Contents |
|---|---|
| `t<N>/run.log` | The live log: one line per stage with duration, avg power, temperature, clock, CPU %, notes |
| `t<N>/samples.csv` | Every sensor sample: `t, stage, power_w, core_w, in_5v_v, temp_c, freq_mhz, cpu_pct, rss_mb, throttled` |
| `t<N>/stages.csv` | Every stage occurrence: `t0, t1, ms, avg_w, energy_j, energy_above_idle_j, temp_max_c` |
| `t<N>/summary.json` | Per-stage stats, per-frame and cold-event totals, throttle verdict, detections |
| `t<N>/timeline.png` | **Power, temperature and CPU clock vs time**, stages shaded |
| `t<N>/timeline_zoom.png` | The same for one frame, every stage labelled |
| `t<N>/annotated/` | Images with bounding boxes |
| `compare_power_temp.png` | Power and temperature vs time, one line per thread count |
| `compare_frame.png` | Where one frame's time and energy go, per thread count |
| `compare_summary.md` | The numbers as a table |

Options: `--threads N...` (default `1 2 4`) · `--reps 3` · `--hz 5` · `--idle 5` · `--cool-to 55` (0 = off) ·
`--cool-timeout 600` · `--det-model FILE` (FP32 by default; INT8 works but isn't the focus) · `--no-classify` · `--out DIR`.

How to read the numbers:
- A `~` before the power in the log means the stage was shorter than one sample period (200 ms), so the
  nearest sample is shown. Energy for short stages is interpolated between samples. Treat it as an estimate.
- The throttle line at the end of each run must read `during run 0x0`; otherwise the CPU slowed down
  mid-run and the timings are pessimistic. The `start` value is sticky since boot and can be ignored.
- The parent reads the libraries and models once before the runs, so `import`/`load_*` are warm-cache
  figures. A real cold boot from SD or USB storage is slower.

### Results: Raspberry Pi 5, FP32, 640×640, 21 Nov 2026

Data and plots: [`profiles/2026-11-21_pi5_fp32_640/`](profiles/2026-11-21_pi5_fp32_640/)
(`compare_summary.md` has every stage). 7 images × 3 reps per thread count, classifier on, each run
started at 54–55 °C. The board has **no heatsink or fan**, and boots from a USB stick.

| | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| detector per frame | 3857 ms | 2143 ms | 1708 ms (1580 cool → 1878 hot) |
| detector power / energy | 3.99 W / 15.4 J | 5.72 W / 12.3 J | 6.96 W / 11.9 J |
| classifier per animal crop | 301 ms | 167 ms | 159 ms |
| decode + letterbox + NMS + draw + encode | 45 ms | 45 ms | 48 ms |
| write to disk (mean; mostly 0 ms with 0.3–3.9 s stalls) | 498 ms | 259 ms | 305 ms |
| **one frame, decode → write** | **4701 ms, 17.8 J** | **2615 ms, 14.2 J** | **2221 ms, 13.9 J** |
| startup (import, load, warm-up) | 4.58 s | 2.71 s | 2.12 s |
| **cold event: startup + 5 frames** | **28.1 s, 107 J** | **15.8 s, 85 J** | **13.2 s, 82 J** |
| idle power | 2.15 W | 1.73 W | 1.71 W |
| temperature, start → max | 54 → 73 °C | 55 → 83 °C | 55 → 86.5 °C |
| throttled during run | no (`0x0`) | yes (`0x8`, last frames +1 %) | yes (`0xe`, clock down to 1500 MHz, +19 %) |

What it shows:
- **The detector is 85–90 % of every frame's time and energy.** Everything else except the disk write is under 50 ms.
- **More threads use less energy per frame** (17.8 → 13.9 J) despite drawing more power. The job
  finishes sooner, and fixed overheads stop accruing earlier.
- **Without cooling, 4 threads cannot be sustained.** The board crosses 80 °C within about 15 s of
  load and the firmware cuts the clock. Any multi-thread figure for a fanless enclosure must be measured hot.
- **Disk writes stall, not compute.** Most JPEG writes take under 1 ms, but some block for up to
  3.9 s while the USB stick flushes. Power drops to about 2 W during the stall. Test the real
  SD card for the camera's write path.
- Power is the SoC rails only (PMIC), so it excludes USB, the camera and the 5 V regulator loss.
  Idle at 1.7–2.2 W is a Pi 5 figure, not the target design's deep-sleep budget.

## What `bench.py` prints, and which requirement it answers

| Output | Why | Requirement |
|---|---|---|
| import + model load + first inference | Wake time of a power-gated AI domain; paid on every cold event | AI-05, Appendix A-B |
| per-stage mean / p50 / p90 / max | Where the time goes: JPEG decode, letterbox, detector, NMS, classifier per crop | AI-05 |
| `--sizes 640 480 320` sweep | Latency vs input size, with a detection sanity check | AI-03 (320–640 inputs) |
| `--threads` sweep | Single-core figure approximates a smaller SoC; all-core is the Pi ceiling | AI-05 |
| peak RSS | RAM floor for the target processor | AI-05 |
| event budget | Cold wake + N-frame burst vs the 60 s alert budget | CAP-02, CAP-08 |
| J/event, events per 50 Wh | Needs `--power-w`; feeds the workload × days battery model | §8, Appendix A-C |

Note: CAP-01 / OPT-10 (≤ 0.5 s trigger-to-first-frame) is a capture requirement, not an inference one.
It is met by the camera path, with AI running after the frames are stored.

## INT8 detector

No INT8 MegaDetector is published, so `quantize.py` makes one from the FP32 ONNX with onnxruntime static
quantization: QDQ format, per-channel INT8 weights, UINT8 activations, MinMax calibration.

```bash
.venv/bin/pip install -r requirements-quant.txt
.venv/bin/python quantize.py --calib test_images            # -> models/megadetectorv6_int8.onnx (43 MB)
.venv/bin/python compare.py test_images --cand models/megadetectorv6_int8.onnx --size 640
.venv/bin/python bench.py test_images --det-model models/megadetectorv6.onnx models/megadetectorv6_int8.onnx \
    --sizes 640 480 320 --threads 1 2
.venv/bin/python sparrow_infer.py test_images --det-model models/megadetectorv6_int8.onnx --out results_int8
```

The model is generated, not committed. Build it on each machine (about 1 min), or copy the `.onnx` across.

**The Detect head must stay FP32** (the default, `--head fp32`). The last tensor concatenates box
coordinates (0–640) with class scores (0–1). Quantizing it to 8 bits rounds every score to zero:
`--head int8` gives a 26 MB model that detects **nothing** (0 of 4 boxes).

### Results, Ubuntu (WSL2) on i7-1250U, 20 Nov 2026

Detector only, mean of 15 frames, onnxruntime 1.32, laptop on AC:

| Input | Threads | FP32 ms | INT8 ms | Speed-up | INT8 first inference |
|---|---|---|---|---|---|
| 640 | 1 | 2918 | 1627 | 1.8× | 1.61 s |
| 480 | 1 | 1557 | 942 | 1.7× | 0.95 s |
| 320 | 1 | 570 | 423 | 1.3× | 0.45 s |
| 640 | 2 | 1617 | 1227 | 1.3× | 1.16 s |
| 480 | 2 | 911 | 694 | 1.3× | 0.70 s |
| 320 | 2 | 459 | 346 | 1.3× | 0.38 s |

Cold-wake event (import + load + first inference + 5-frame burst incl. classifier), 1 thread:
FP32 640 → 21.2 s, INT8 640 → 11.7 s, INT8 320 → 4.6 s, against the 60 s alert budget.

Agreement with FP32 (`compare.py`): 4/4 boxes kept at 640 and 320, mean IoU 0.977 / 0.992,
confidence shift ≤ 0.044 / ≤ 0.009. Model size 101 → 43 MB.

Caveats:
- **Calibration and the agreement check use the same 4 daytime squirrel images.** That proves the INT8
  graph works, not that it holds up on night IR or elephants. Recalibrate on ~100–300 varied local frames
  (day + night IR, empty frames, elephants) and check `compare.py` on a *separate* set before trusting it.
- More than 2 threads does not help on this laptop (efficiency cores, 15 W limit); 4 threads measured
  slower than 2 in the FP32 sweep.

### Results, Raspberry Pi 5 (4 GB, Cortex-A76), 21 Nov 2026

Raspberry Pi OS 64-bit, Python 3.13, onnxruntime 1.32, 5 V / 5 A supply (5.13 V at the PMIC), **no active
cooler**. Detector only, mean of 15 frames; FP32 ran first, INT8 second:

| Input | Threads | FP32 ms | INT8 ms | Speed-up | INT8 first inference |
|---|---|---|---|---|---|
| 640 | 4 | 1814 | 884 | 2.1× | 0.71 s |
| 480 | 4 | 1053 | 506 | 2.1× | 0.46 s |
| 320 | 4 | 458 | 225 | 2.0× | 0.19 s |
| 640 | 2 | 2480 | 1185 | 2.1× | 1.19 s |
| 640 | 1 | 3884 | 1837 | 2.1× | 1.93 s |
| 320 | 1 | 939 | 451 | 2.1× | 0.46 s |

Other stages per frame: JPEG decode ~5 ms, letterbox 8–43 ms, classifier 170–300 ms per animal crop.
Peak RSS 485 MB with both models loaded.

Cold-wake event (load + first inference + 5-frame burst incl. classifier), 4 threads:
FP32 640 → 16.2 s, **INT8 640 → 6.9 s**, INT8 320 → 3.3 s, against the 60 s alert budget.

Agreement with FP32 on the Pi: 4/4 boxes at 640 and 320, mean IoU 0.977 / 0.991, confidence shift ≤ 0.051.

**Thermal caveat:** the board went from 49 °C / `throttled=0x0` to 83 °C with the soft temperature limit
active (`0xe0008`) during the run; it never reported under-voltage. INT8 ran last, when the board was
hottest, so its speed-up is if anything understated. Rerun with the active cooler before quoting
absolute Pi numbers.

INT8 gains more on the Pi (2.0–2.1×) than on the x86 laptop (1.3–1.8×): the Cortex-A76 has fast INT8
dot-product instructions, while FP32 on it is comparatively slow.

## Options

`sparrow_infer.py`: `--det-thres 0.4` · `--iou 0.5` · `--clf-thres 0.8` · `--no-classify` ·
`--clf-preproc {pytorch-wildlife,sparrow}` · `--threads N` · `--det-model FILE` · `--out DIR`.

`bench.py`: `--det-model FILE...` · `--sizes` · `--threads` · `--runs 20` · `--warmup 3` · `--burst 5` ·
`--power-w W` · `--no-classify` · `--json FILE`.

`quantize.py`: `--calib DIR...` · `--n-calib 100` · `--size 640` · `--method {minmax,percentile,entropy}` ·
`--head {fp32,int8}` · `--out FILE`.

## Fidelity to SPARROW

Checked against SPARROW's original torch code on 5 image sizes (640², 1920×1080, 1001×777, 480×800, 320×240):

| Stage | max difference vs original |
|---|---|
| Letterbox input tensor | 1.8e-7 (float rounding) |
| Detector raw output | 3.8e-4 (float noise) |
| Boxes after NMS + rescale | 0 px |
| Classifier input (both modes) | 0 |

## ⚠ Classifier preprocessing: SPARROW vs training

SPARROW's `preprocess_classification()` feeds the classifier raw 0–1 pixels. PytorchWildlife, where the
model comes from, uses `Resize(224)` + **ImageNet mean/std normalisation**
(`Classification_Inference_Transform`), and the ONNX graph has no normalisation built in (its first op is a `Conv`).
That makes SPARROW's version look like a bug.

- Default `--clf-preproc pytorch-wildlife`: the training transform.
- `--clf-preproc sparrow`: bit-exact with what a SPARROW unit does.

The detector is unaffected. The classifier only knows 36 **Amazonian** genera. On Indian fauna expect
"Unknown" or wrong genera, so use `--no-classify` or swap in a local classifier (e.g. an elephant-vs-other
head, per AI-01).

## Licences

Check before shipping (AI-10): MegaDetector V6 variants carry different weight licences (some MIT/Apache,
YOLO-derived ones may carry GPL/AGPL-family terms). Confirm the licence of `MDV6b-yolov9c` in the MegaDetector
model zoo before it goes into a product, and benchmark an MIT/Apache variant alongside it.
