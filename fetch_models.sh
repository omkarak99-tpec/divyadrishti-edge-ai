#!/bin/bash
# Download the two ONNX models from Zenodo (same URLs as microsoft/SPARROW's setup script)
# and verify their SHA-256. Safe to re-run: verified files are skipped.
set -euo pipefail
cd "$(dirname "$0")/models"

fetch() {  # name url sha256
    if [ -f "$1" ] && echo "$3  $1" | sha256sum -c --status; then
        echo "ok      $1"; return
    fi
    echo "fetch   $1"
    curl -fL --retry 3 -o "$1.part" "$2"
    echo "$3  $1.part" | sha256sum -c --status || { echo "SHA-256 mismatch for $1" >&2; rm -f "$1.part"; exit 1; }
    mv "$1.part" "$1"
    echo "ok      $1"
}

fetch megadetectorv6.onnx \
    "https://zenodo.org/records/14661733/files/MDV6b-yolov9c.onnx?download=1" \
    ef9d9e8cc767d7bc987c529e7596604f67ef577c3f6f0af8ecd97d23afa90355
fetch ai4g_amazon_v2.onnx \
    "https://zenodo.org/records/15041754/files/AI4GAmazonClassificationV2.onnx?download=1" \
    7b84fdec9ef19bf4b4430d2ecd679ddf67cf8035dee51da94a2a315ce49ce148
