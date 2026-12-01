#!/usr/bin/env bash
# Set up n100-yoloism on Ubuntu (x86, e.g. Intel N100). Run from the repo root:
#   bash scripts/install_ubuntu.sh
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== apt packages: Python, webcam tools, Intel iGPU compute driver (OpenCL/Level Zero)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip v4l-utils clinfo
# The iGPU driver package names differ slightly between Ubuntu releases; install what exists.
for pkg in intel-opencl-icd libze-intel-gpu1 libze1 intel-level-zero-gpu; do
  if apt-cache show "$pkg" >/dev/null 2>&1; then sudo apt-get install -y "$pkg"; fi
done

echo "== virtualenv"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "== user $USER needs the video group (webcam) and render group (iGPU)"
sudo usermod -aG video,render "$USER" || true

echo
echo "OpenVINO devices (GPU = iGPU; if it is missing, log out and back in, then check again):"
.venv/bin/python -c "import openvino as ov; print('  ', ov.Core().available_devices)"
echo
echo "Webcam formats:"
v4l2-ctl --list-formats-ext -d /dev/video0 2>/dev/null | grep -E "MJPG|YUYV|Size" | head -20 || echo "  (no /dev/video0 found)"
echo
echo "Next:"
echo "  .venv/bin/python scripts/benchmark.py --source 0 --seconds 15"
echo "  .venv/bin/python -m yoloism --source 0"
