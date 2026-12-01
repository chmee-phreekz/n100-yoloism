#!/usr/bin/env python3
"""Export YOLO .pt weights to OpenVINO (Intel) or NCNN (Raspberry Pi). Run on a PC.

    pip install ultralytics
    python scripts/export_models.py                                   # yolo11n-pose, OpenVINO, three sizes
    python scripts/export_models.py --format ncnn                     # same for the Pi
    python scripts/export_models.py --weights best.pt --name mic --sizes 640x384

Each size becomes models/<format>/<name>_<W>x<H>/.
Inputs are 16:9-ish (width x height, multiples of 32) so no compute is
wasted on letterbox bars for a widescreen camera.
"""

import argparse
import os
import shutil

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo11n-pose.pt")
    p.add_argument("--name", help="output name prefix (default: weights file name)")
    p.add_argument("--format", choices=["openvino", "ncnn"], default="openvino")
    p.add_argument("--sizes", nargs="+", help="WxH (default: 416x256 640x384 960x544 for OpenVINO, "
                                              "320x192 416x256 640x384 for NCNN)")
    args = p.parse_args()

    name = args.name or os.path.splitext(os.path.basename(args.weights))[0]
    sizes = args.sizes or (["416x256", "640x384", "960x544"] if args.format == "openvino"
                           else ["320x192", "416x256", "640x384"])
    for size in sizes:
        w, h = (int(v) for v in size.lower().split("x"))
        assert w % 32 == 0 and h % 32 == 0, "sizes must be multiples of 32"
        out = YOLO(args.weights).export(format=args.format, imgsz=(h, w), half=True)
        dst = os.path.join(ROOT, "models", args.format, f"{name}_{w}x{h}")
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        shutil.copy(os.path.join(out, "metadata.yaml"), dst)
        if args.format == "ncnn":
            for f in ("model.ncnn.param", "model.ncnn.bin"):
                shutil.copy(os.path.join(out, f), dst)
        else:
            stem = os.path.splitext(os.path.basename(args.weights))[0]
            shutil.copy(os.path.join(out, stem + ".xml"), os.path.join(dst, "model.xml"))
            shutil.copy(os.path.join(out, stem + ".bin"), os.path.join(dst, "model.bin"))
        shutil.rmtree(out, ignore_errors=True)
        print("->", dst)


if __name__ == "__main__":
    main()
