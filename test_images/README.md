# Test images

Seven camera-trap frames, each with exactly one clearly visible animal, so a correct run is easy to check by eye.
Expected results are what FP32 MegaDetector V6 produced at 640×640 on the Raspberry Pi 5 (21 Nov 2026);
any thread count gives the same boxes.

| File | Size | What a person sees | Expected detector output | Classifier (Amazon, 36 genera) |
|---|---|---|---|---|
| `leopard_night_clear.jpg` | 1280×854 | Night flash. Leopard walking left, whole body, centre-right; eyeshine | 1 × animal, conf 0.95, box (337, 337)–(1279, 847) | *Leopardus* 0.97 (wrong genus: no Indian species in this model) |
| `leopard_night_mist.jpg` | 1280×849 | Night flash in mist / glare on the left. Leopard walking left, centre | 1 × animal, conf 0.94, box (446, 258)–(1094, 515) | *Leopardus* 0.61 |
| `sambar_night.jpg` | 1280×929 | Night flash. Sambar stag, head and shoulders, fern caught on antlers, left half | 1 × animal, conf 0.96, box (0, 1)–(650, 929) | *Bos* 1.00 (wrong) |
| `squirrel_1.jpg` | 640×640 | Day. Small squirrel, upper right | 1 × animal, conf 0.82, box (517, 194)–(567, 242) | Unknown 0.96 |
| `squirrel_2.jpg` | 640×640 | Day. Small squirrel, left | 1 × animal, conf 0.54, box (83, 261)–(120, 312) | Unknown 0.62 |
| `squirrel_3.jpg` | 640×640 | Day. Small squirrel, left | 1 × animal, conf 0.72, box (76, 276)–(105, 331) | *Dasyprocta* 0.63 |
| `squirrel_4.jpg` | 640×640 | Day. Small squirrel, left | 1 × animal, conf 0.75, box (75, 283)–(104, 335) | *Dasyprocta* 1.00 |

Boxes are `(x1, y1)–(x2, y2)` in pixels of the original image. Annotated copies are written to
`runs/<session>/t<N>/annotated/` by `profile_run.py`, or to `results/` by `sparrow_infer.py --out results`.

What to look for: every image gives exactly one `animal` box around the animal. The classifier
labels are expected to be wrong for Indian fauna (see the main README); use `--no-classify` or a local model.

## Sources

| File | Source | Author | Licence |
|---|---|---|---|
| `leopard_night_clear.jpg` | [Wikimedia Commons: Leopard at Night.jpg](https://commons.wikimedia.org/wiki/File:Leopard_at_Night.jpg) | Dasdhritiman | CC BY-SA 4.0 |
| `leopard_night_mist.jpg` | [Wikimedia Commons: Leopard Tengapani.jpg](https://commons.wikimedia.org/wiki/File:Leopard_Tengapani.jpg) | Rohit Naniwadekar | CC BY-SA 4.0 |
| `sambar_night.jpg` | [Wikimedia Commons: King Sambar.jpg](https://commons.wikimedia.org/wiki/File:King_Sambar.jpg) | Dasdhritiman | CC BY-SA 4.0 |
| `squirrel_1..4.jpg` | [microsoft/CameraTraps (PytorchWildlife) demo data](https://github.com/microsoft/CameraTraps) | Microsoft | MIT |

The three night images are the 1280 px-wide renditions served by Wikimedia, otherwise unmodified.
CC BY-SA 4.0 requires this attribution and that redistributed copies keep the same licence.
