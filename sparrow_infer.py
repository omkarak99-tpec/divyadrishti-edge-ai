#!/usr/bin/env python3
"""
Standalone SPARROW image inference: MegaDetector V6 + AI4G Amazon classifier (ONNX).

Isolated from microsoft/SPARROW sparrow/inference.py + utils/detection_utils.py.
Dependencies: onnxruntime, numpy, pillow only (no torch, no server, no Docker).

Pipeline (same as SPARROW):
  1. Letterbox image to 640x640 (bilinear, pad value 114) -> MegaDetector V6 (YOLOv9c)
  2. Per-class NMS (conf >= 0.4, IoU 0.5), boxes scaled back to the original image
  3. For each "animal" box: crop -> 224x224 -> AI4G Amazon classifier -> softmax
     (top-1 below 0.8 is reported as "Unknown", as in SPARROW)

Usage:
  python3 sparrow_infer.py IMAGE_OR_FOLDER [...] [--out results_dir] [--no-classify]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFile, ImageFont

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = os.path.dirname(os.path.abspath(__file__))
DET_MODEL = os.path.join(HERE, "models", "megadetectorv6.onnx")
CLF_MODEL = os.path.join(HERE, "models", "ai4g_amazon_v2.onnx")
CLF_LABELS = os.path.join(HERE, "models", "ai4g_amazon_v2_labels.json")

MD_CLASSES = {0: "animal", 1: "person", 2: "vehicle"}
MD_COLORS = {0: "red", 1: "blue", 2: "purple"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
IMG_EXTS = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------
# Pre-processing (numpy ports of the torch code in SPARROW)
# ----------------------------------------------------------------------------
def _src_index(out_len, in_len):
    """torch upsample_bilinear2d source indices (align_corners=False, antialias=False)."""
    scale = in_len / out_len
    src = (np.arange(out_len, dtype=np.float32) + 0.5) * scale - 0.5
    src = np.maximum(src, 0.0)
    i0 = np.minimum(src.astype(np.int64), in_len - 1)
    i1 = np.minimum(i0 + 1, in_len - 1)
    frac = (src - i0).astype(np.float32)
    return i0, i1, frac


def resize_bilinear_chw(im, out_h, out_w):
    """Bilinear resize of a float CHW array, matching torchvision T.Resize(antialias=False) on tensors."""
    _, h, w = im.shape
    y0, y1, fy = _src_index(out_h, h)
    x0, x1, fx = _src_index(out_w, w)
    fy = fy[None, :, None]
    fx = fx[None, None, :]
    top = im[:, y0][:, :, x0] * (1 - fx) + im[:, y0][:, :, x1] * fx
    bot = im[:, y1][:, :, x0] * (1 - fx) + im[:, y1][:, :, x1] * fx
    return top * (1 - fy) + bot * fy


def letterbox(img, size=640):
    """SPARROW letterbox(): keep aspect, bilinear resize, centre-pad with 114. Returns [1,3,size,size] float32."""
    im = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0  # == T.ToTensor()
    h, w = im.shape[1:]
    r = min(size / h, size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    if (w, h) != (new_w, new_h):
        im = resize_bilinear_chw(im, new_h, new_w)
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh + 0.1)), int(round(dh - 0.1))
    im = np.pad(im * 255.0, ((0, 0), (top, bottom), (left, right)), constant_values=114.0) / 255.0
    return im[None].astype(np.float32)


def preprocess_crop(crop, mode):
    """
    mode="pytorch-wildlife": Resize(224) bilinear + ImageNet normalisation (how the
        classifier was trained; PytorchWildlife Classification_Inference_Transform).
    mode="sparrow": PIL default resize, no normalisation (exactly what SPARROW's inference.py does).
    """
    if mode == "sparrow":
        crop = crop.resize((224, 224))
        x = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
    else:
        crop = crop.resize((224, 224), Image.BILINEAR)
        x = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x[None].astype(np.float32)


# ----------------------------------------------------------------------------
# Post-processing (numpy ports of utils/detection_utils.py)
# ----------------------------------------------------------------------------
def nms(boxes, scores, iou_thres):
    """Greedy NMS, same semantics as torchvision.ops.nms (suppress IoU > thres)."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


def postprocess(raw, conf_thres, iou_thres, max_det=300):
    """raw: [1, 4+K, N] YOLO output -> [M, 6] (x1, y1, x2, y2, conf, cls) in 640x640 space."""
    x = raw[0].T  # [N, 4+K]
    cx, cy, w, h = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores = x[:, 4:]
    cls = scores.argmax(1)
    conf = scores.max(1)
    m = conf >= conf_thres
    boxes, conf, cls = boxes[m], conf[m], cls[m]
    if not len(conf):
        return np.zeros((0, 6), dtype=np.float32)
    # Per-class NMS (== torchvision batched_nms): offset boxes by class so classes never overlap
    offset = cls[:, None].astype(np.float32) * (boxes.max() + 1)
    keep = nms(boxes + offset, conf, iou_thres)[:max_det]
    return np.concatenate([boxes[keep], conf[keep, None], cls[keep, None].astype(np.float32)], axis=1)


def scale_boxes(boxes, img_w, img_h, size=640):
    """Undo letterbox: 640x640 coords -> original image pixels, clipped."""
    gain = min(size / img_w, size / img_h)
    pad_w, pad_h = (size - img_w * gain) / 2, (size - img_h * gain) / 2
    boxes = boxes.copy()
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_w) / gain).clip(0, img_w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_h) / gain).clip(0, img_h)
    return boxes


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
class SparrowPipeline:
    def __init__(self, threads, classify, clf_mode, det_model=DET_MODEL):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(det_model, so, providers=prov)
        self.det_in = self.det.get_inputs()[0].name
        self.clf = None
        self.clf_mode = clf_mode
        if classify:
            self.clf = ort.InferenceSession(CLF_MODEL, so, providers=prov)
            self.clf_in = self.clf.get_inputs()[0].name
            with open(CLF_LABELS) as f:
                self.labels = {int(k): v for k, v in json.load(f).items()}

    def __call__(self, img, det_thres, iou_thres, clf_thres):
        t0 = time.perf_counter()
        raw = self.det.run(None, {self.det_in: letterbox(img)})[0]
        t_det = time.perf_counter() - t0
        det = postprocess(raw, det_thres, iou_thres)
        det[:, :4] = scale_boxes(det[:, :4], *img.size)

        results, t_clf = [], 0.0
        for x1, y1, x2, y2, conf, c in det:
            c = int(c)
            r = {"bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                 "detector_class": MD_CLASSES.get(c, str(c)), "detector_conf": round(float(conf), 4),
                 "label": MD_CLASSES.get(c, str(c)), "conf": round(float(conf), 4)}
            if c == 0 and self.clf is not None:
                t1 = time.perf_counter()
                logits = self.clf.run(None, {self.clf_in: preprocess_crop(img.crop((x1, y1, x2, y2)), self.clf_mode)})[0][0]
                t_clf += time.perf_counter() - t1
                p = softmax(logits.astype(np.float32))
                k = int(p.argmax())
                top3 = p.argsort()[::-1][:3]
                r["species_top3"] = [[self.labels[int(i)], round(float(p[i]), 4)] for i in top3]
                r["label"] = self.labels[k] if p[k] >= clf_thres else "Unknown"
                r["conf"] = round(float(p[k]), 4)
            results.append(r)
        return results, t_det, t_clf


def draw(img, results):
    out = img.copy()
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    for r in results:
        x1, y1, x2, y2 = r["bbox"]
        col = MD_COLORS.get(list(MD_CLASSES.values()).index(r["detector_class"]), "white")
        d.rectangle([x1, y1, x2, y2], outline=col, width=3)
        txt = f'{r["label"]} {r["conf"]:.2f}'
        tb = d.textbbox((x1, y1 - 14), txt, font=font)
        d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=col)
        d.text((x1, y1 - 14), txt, font=font, fill="white")
    return out


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMG_EXTS))
        else:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("--out", help="folder for annotated images + results.json")
    ap.add_argument("--det-thres", type=float, default=0.4, help="detector confidence (SPARROW default 0.4)")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold (SPARROW default 0.5)")
    ap.add_argument("--clf-thres", type=float, default=0.8, help="below this, species -> Unknown (SPARROW 0.8)")
    ap.add_argument("--no-classify", action="store_true", help="detector only")
    ap.add_argument("--clf-preproc", choices=["pytorch-wildlife", "sparrow"], default="pytorch-wildlife",
                    help="classifier crop preprocessing (see README)")
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="ONNXRuntime threads")
    ap.add_argument("--det-model", default=DET_MODEL, help="detector ONNX (e.g. models/megadetectorv6_int8.onnx)")
    a = ap.parse_args()

    files = collect(a.inputs)
    if not files:
        sys.exit("no images found")
    t = time.perf_counter()
    pipe = SparrowPipeline(a.threads, not a.no_classify, a.clf_preproc, a.det_model)
    print(f"models loaded in {time.perf_counter() - t:.1f} s  (detector {os.path.basename(a.det_model)}, "
          f"onnxruntime {ort.__version__}, {a.threads} threads)")
    if a.out:
        os.makedirs(a.out, exist_ok=True)

    all_res = {}
    for f in files:
        img = Image.open(f).convert("RGB")
        res, t_det, t_clf = pipe(img, a.det_thres, a.iou, a.clf_thres)
        all_res[os.path.basename(f)] = res
        summary = ", ".join(f'{r["label"]} {r["conf"]:.2f}' for r in res) or "blank"
        print(f"{os.path.basename(f)}  [{img.width}x{img.height}]  det {t_det*1e3:.0f} ms  clf {t_clf*1e3:.0f} ms  ->  {summary}")
        if a.out and res:
            draw(img, res).save(os.path.join(a.out, os.path.basename(f)), quality=90)

    if a.out:
        with open(os.path.join(a.out, "results.json"), "w") as fh:
            json.dump(all_res, fh, indent=2)
        print(f"wrote {os.path.join(a.out, 'results.json')}")


if __name__ == "__main__":
    main()
