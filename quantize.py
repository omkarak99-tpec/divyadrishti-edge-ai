#!/usr/bin/env python3
"""
Make an INT8 MegaDetector V6 with onnxruntime static quantization (QDQ, per-channel weights).

No INT8 MegaDetector is published, so this builds one from models/megadetectorv6.onnx:
  1. quant_pre_process   : constant folding + shape inference (needed for good QDQ placement)
  2. calibration         : run camera-trap images through the FP32 graph, record activation ranges
  3. quantize_static     : INT8 weights (per channel) + UINT8 activations, QDQ format
The Detect head (/model.22/: box decode, DFL, final class sigmoid) is kept in FP32 by default.
It is a tiny part of the compute and quantizing it is the usual cause of shifted boxes and scores.

Usage:
  python3 quantize.py --calib calib_images                     # -> models/megadetectorv6_int8.onnx
  python3 quantize.py --calib calib_images --head int8 --out models/megadetectorv6_int8_fullhead.onnx
Then check accuracy against FP32 with compare.py before trusting the timing.

Extra dependencies: onnx, sympy (pip install -r requirements-quant.txt).
"""

import argparse
import os
import random
import sys
import tempfile
import time

import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

import sparrow_infer as si


class ImageReader(CalibrationDataReader):
    def __init__(self, files, input_name, size):
        self.files, self.input_name, self.size = files, input_name, size
        self.i = 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        f = self.files[self.i]
        self.i += 1
        print(f"  calib {self.i:3d}/{len(self.files)}  {os.path.basename(f)}", flush=True)
        return {self.input_name: si.letterbox(Image.open(f).convert("RGB"), self.size)}

    def rewind(self):
        self.i = 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=si.DET_MODEL, help="FP32 detector")
    ap.add_argument("--out", default=os.path.join(si.HERE, "models", "megadetectorv6_int8.onnx"))
    ap.add_argument("--calib", nargs="+", required=True, help="calibration image files/folders (day AND night IR)")
    ap.add_argument("--n-calib", type=int, default=100, help="max calibration images (random sample)")
    ap.add_argument("--size", type=int, default=640, help="calibration input size")
    ap.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax")
    ap.add_argument("--head", choices=["fp32", "int8"], default="fp32", help="keep the Detect head in FP32")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = si.collect(a.calib)
    if not files:
        sys.exit("no calibration images found")
    random.Random(a.seed).shuffle(files)
    files = files[:a.n_calib]

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "pre.onnx")
        print("pre-processing graph (constant folding + shape inference)")
        try:
            quant_pre_process(a.model, pre, skip_symbolic_shape=False)
        except Exception as e:  # dynamic H/W defeats symbolic inference on this export; ONNX inference is enough
            print(f"  symbolic shape inference failed ({e}); using ONNX shape inference only")
            quant_pre_process(a.model, pre, skip_symbolic_shape=True)

        m = onnx.load(pre)
        input_name = m.graph.input[0].name
        exclude = [n.name for n in m.graph.node if a.head == "fp32" and n.name.startswith("/model.22/")]
        n_conv = sum(n.op_type == "Conv" for n in m.graph.node)
        print(f"{len(m.graph.node)} nodes, {n_conv} Conv; keeping {len(exclude)} Detect-head nodes in FP32")
        del m

        method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                  "entropy": CalibrationMethod.Entropy}[a.method]
        print(f"calibrating on {len(files)} images at {a.size}x{a.size}, method={a.method}")
        quantize_static(
            pre, a.out, ImageReader(files, input_name, a.size),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=method,
            nodes_to_exclude=exclude,
            extra_options={"CalibTensorRangeSymmetric": False, "ActivationSymmetric": False},
        )

    fp, q = os.path.getsize(a.model) / 1e6, os.path.getsize(a.out) / 1e6
    print(f"wrote {a.out}  {q:.1f} MB (FP32 {fp:.1f} MB, {fp / q:.1f}x smaller)  in {time.perf_counter() - t0:.0f} s")
    with open(a.out + ".calib.txt", "w") as fh:  # record exactly what it was calibrated on
        fh.write(f"method={a.method} size={a.size} head={a.head} seed={a.seed} n={len(files)}\n")
        fh.writelines(os.path.basename(f) + "\n" for f in files)


if __name__ == "__main__":
    main()
