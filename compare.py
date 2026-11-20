#!/usr/bin/env python3
"""
Accuracy check: does a quantized (or any other) detector agree with the FP32 reference?

For each image both models run the identical pipeline (letterbox, NMS, rescale). FP32 boxes are the
reference; a candidate box matches if it has the same class and IoU >= 0.5.
Reports, per image and overall:
  agreement recall    : FP32 boxes the candidate also found   (missed elephants live here)
  agreement precision : candidate boxes FP32 also found       (extra false alerts live here)
  mean IoU / mean |dconf| over matched boxes, and the max conf shift
This is agreement with FP32, not accuracy against ground truth. Use images NOT used for calibration.

Usage:
  python3 compare.py --cand models/megadetectorv6_int8.onnx IMAGES... [--size 640] [--json out.json]
"""

import argparse
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

import sparrow_infer as si


def detect(sess, name, img, size, thres, iou):
    raw = sess.run(None, {name: si.letterbox(img, size)})[0]
    d = si.postprocess(raw, thres, iou)
    d[:, :4] = si.scale_boxes(d[:, :4], *img.size, size=size)
    return d


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(ref, cand, thr=0.5):
    """Greedy one-to-one match by IoU, same class only. Returns list of (i_ref, i_cand, iou)."""
    if not len(ref) or not len(cand):
        return []
    m = iou_matrix(ref[:, :4], cand[:, :4])
    m[ref[:, 5][:, None] != cand[:, 5][None, :]] = 0
    pairs = []
    while True:
        i, j = np.unravel_index(m.argmax(), m.shape)
        if m[i, j] < thr:
            return pairs
        pairs.append((i, j, float(m[i, j])))
        m[i, :] = 0
        m[:, j] = 0


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--ref", default=si.DET_MODEL, help="reference detector (FP32)")
    ap.add_argument("--cand", required=True, help="candidate detector (e.g. INT8)")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--det-thres", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--json")
    a = ap.parse_args()

    ref, cand = session(a.ref, a.threads), session(a.cand, a.threads)
    rn, cn = ref.get_inputs()[0].name, cand.get_inputs()[0].name
    files = si.collect(a.inputs)

    n_ref = n_cand = n_match = 0
    ious, dconf, rows = [], [], []
    for f in files:
        img = Image.open(f).convert("RGB")
        r = detect(ref, rn, img, a.size, a.det_thres, a.iou)
        c = detect(cand, cn, img, a.size, a.det_thres, a.iou)
        p = match(r, c)
        n_ref, n_cand, n_match = n_ref + len(r), n_cand + len(c), n_match + len(p)
        ious += [x[2] for x in p]
        dconf += [abs(float(r[i, 4] - c[j, 4])) for i, j, _ in p]
        cls = lambda d: [si.MD_CLASSES[int(k)] for k in d[:, 5]]  # noqa: E731
        rows.append({"image": os.path.basename(f), "ref": cls(r), "cand": cls(c), "matched": len(p),
                     "ref_conf": [round(float(v), 3) for v in r[:, 4]],
                     "cand_conf": [round(float(v), 3) for v in c[:, 4]]})
        flag = "" if len(p) == len(r) == len(c) else "   <-- differs"
        print(f"{os.path.basename(f):40s} FP32 {len(r)}  cand {len(c)}  matched {len(p)}{flag}")

    rec = n_match / n_ref if n_ref else 1.0
    prec = n_match / n_cand if n_cand else 1.0
    summary = {"images": len(files), "ref_boxes": n_ref, "cand_boxes": n_cand, "matched": n_match,
               "agreement_recall": rec, "agreement_precision": prec,
               "mean_iou": float(np.mean(ious)) if ious else None,
               "mean_abs_dconf": float(np.mean(dconf)) if dconf else None,
               "max_abs_dconf": float(np.max(dconf)) if dconf else None}
    print("\n" + "=" * 70)
    print(f"{os.path.basename(a.cand)} vs {os.path.basename(a.ref)}  at {a.size}x{a.size}, {len(files)} images")
    print(f"  FP32 boxes {n_ref}, candidate boxes {n_cand}, matched {n_match}")
    print(f"  agreement recall    {rec:6.1%}   (FP32 detections the candidate kept)")
    print(f"  agreement precision {prec:6.1%}   (candidate detections FP32 agrees with)")
    if ious:
        print(f"  mean IoU {summary['mean_iou']:.3f}   mean |dconf| {summary['mean_abs_dconf']:.3f}   "
              f"max |dconf| {summary['max_abs_dconf']:.3f}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"summary": summary, "images": rows}, fh, indent=2)
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
