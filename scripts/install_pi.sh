#!/usr/bin/env bash
# Set up yoloism on Raspberry Pi OS Lite (64-bit). Run from the repo root:
#   bash scripts/install_pi.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$(uname -m)" != "aarch64" ]; then
  echo "Warning: this is not a 64-bit OS ($(uname -m)). NCNN is much slower on 32-bit; use Pi OS Lite 64-bit." >&2
fi

echo "== apt packages (OpenCV, numpy, aiohttp from Debian: prebuilt, no long compiles)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-opencv python3-numpy python3-aiohttp v4l-utils

echo "== virtualenv with access to the apt packages"
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-pi.txt

echo "== user $USER needs the video group for the webcam"
sudo usermod -aG video "$USER" || true

# A 1 GB Pi benefits from a bit more swap during installs; inference itself needs ~150 MB.
if [ -f /etc/dphys-swapfile ] && grep -q '^CONF_SWAPSIZE=100$' /etc/dphys-swapfile; then
  echo "== raising swap from 100 MB to 512 MB"
  sudo sed -i 's/^CONF_SWAPSIZE=100$/CONF_SWAPSIZE=512/' /etc/dphys-swapfile
  sudo systemctl restart dphys-swapfile || true
fi

echo
echo "Done. Webcam formats:"
v4l2-ctl --list-formats-ext -d /dev/video0 2>/dev/null | grep -E "MJPG|YUYV|Size" | head -20 || echo "  (no /dev/video0 found)"
echo
echo "Next:"
echo "  .venv/bin/python scripts/benchmark.py --source 0 --seconds 15"
echo "  .venv/bin/python -m yoloism --source 0"
