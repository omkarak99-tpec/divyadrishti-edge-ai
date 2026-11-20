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
| `models/ai4g_amazon_v2_labels.json` | 36 classifier class names |
| `test_images/` | 4 camera-trap frames from the PytorchWildlife demo set |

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

## Options

`sparrow_infer.py`: `--det-thres 0.4` · `--iou 0.5` · `--clf-thres 0.8` · `--no-classify` ·
`--clf-preproc {pytorch-wildlife,sparrow}` · `--threads N` · `--out DIR`.

`bench.py`: `--sizes` · `--threads` · `--runs 20` · `--warmup 3` · `--burst 5` · `--power-w W` ·
`--no-classify` · `--json FILE`.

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
