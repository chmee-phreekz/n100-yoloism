#!/usr/bin/env python3
"""Measure speed and detections for every model in models/ (or the ones given).

    python scripts/benchmark.py --source 0 --seconds 20
    python scripts/benchmark.py --source test.mp4 --threads 4 --threads 3

Prints per model: detection fps, mean/p95 inference time, how many frames
had at least one person, and the mean confidence. Run it while you stand in
front of the camera so the hit rate tells you where detection starts to
suffer at small input sizes.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from yoloism.camera import FrameSource, parse_source  # noqa: E402
from yoloism.pose import Detector, model_backend  # noqa: E402


def cpu_temp() -> str:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return f"{int(f.read()) / 1000:.1f}°C"
    except OSError:
        return "n/a"


def throttled() -> str:
    try:
        import subprocess
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def bench(model: str, source: FrameSource, threads: int, seconds: float, conf: float, device: str) -> dict:
    det = Detector(model, threads=threads, conf=conf, device=device)
    # Warm-up: the first runs are slower (memory allocation, caches).
    item = source.read(timeout=5.0)
    if item is None:
        raise RuntimeError("no frames from source")
    for _ in range(3):
        det.detect(item[2])

    infer, hits, confs, n = [], 0, [], 0
    t_end = time.monotonic() + seconds
    t0 = time.monotonic()
    while time.monotonic() < t_end:
        item = source.read()
        if item is None:
            continue
        res = det.detect(item[2])
        infer.append(det.last_infer_ms)
        n += 1
        if res:
            people = [r.conf for r in res if r.cls == "person"]
            if people:
                hits += 1
                confs.append(max(people))
    elapsed = time.monotonic() - t0
    return {
        "model": det.name,
        "threads": threads,
        "frames": n,
        "fps": n / elapsed if elapsed else 0.0,
        "infer_mean": float(np.mean(infer)) if infer else 0.0,
        "infer_p95": float(np.percentile(infer, 95)) if infer else 0.0,
        "hit_rate": hits / n if n else 0.0,
        "conf_mean": float(np.mean(confs)) if confs else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--models", nargs="*", help="model directories (default: all in models/*/)")
    p.add_argument("--device", action="append",
                   help="OpenVINO device, repeatable: GPU, CPU, AUTO (default: GPU and CPU)")
    p.add_argument("--threads", type=int, action="append", help="NCNN threads, repeatable (default 4)")
    p.add_argument("--seconds", type=float, default=15.0, help="duration per run")
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()

    models = args.models or sorted(glob.glob(os.path.join(ROOT, "models", "*", "*")))
    models = [m for m in models if any(os.path.exists(os.path.join(m, f)) for f in ("model.ncnn.param", "model.xml"))]
    try:
        import openvino
        ov_devices = openvino.Core().available_devices
    except ImportError:
        ov_devices = []
        models = [m for m in models if model_backend(m) != "openvino"]
    devices = args.device or [d for d in ("GPU", "CPU") if d in ov_devices]
    print(f"OpenVINO devices: {ov_devices or 'not installed'}")
    threads = args.threads or [4]

    source = FrameSource(parse_source(args.source), args.width, args.height, args.fps)
    print(f"source {args.source}: {source.width}x{source.height} @ {source.fps:.0f} fps, "
          f"temp {cpu_temp()}, throttled {throttled()}")
    rows = []
    try:
        runs = []
        for m in models:
            for dev in (devices if model_backend(m) == "openvino" else ["CPU"]):
                for t in (threads if dev.upper().startswith("CPU") else [threads[0]]):
                    runs.append((m, dev, t))
        for m, dev, t in runs:
            try:
                r = bench(m, source, t, args.seconds, args.conf, dev)
            except Exception as exc:  # e.g. GPU driver missing
                print(f"  {os.path.basename(m)} on {dev}: failed: {exc}")
                continue
            rows.append(r)
            print(f"  {r['model']:<44} thr={t}  {r['fps']:5.2f} fps  infer {r['infer_mean']:6.1f} ms "
                  f"(p95 {r['infer_p95']:6.1f})  person in {r['hit_rate'] * 100:5.1f}% of frames, "
                  f"conf {r['conf_mean']:.2f}  temp {cpu_temp()}", flush=True)
    finally:
        source.close()

    print(f"\n{'model':<44}  thr    fps  infer_ms  p95_ms  hit%   conf")
    for r in rows:
        print(f"{r['model']:<44} {r['threads']:>4} {r['fps']:6.2f} {r['infer_mean']:9.1f} {r['infer_p95']:7.1f} "
              f"{r['hit_rate'] * 100:5.1f} {r['conf_mean']:6.2f}")
    if throttled() != "n/a":
        print(f"\nthrottled: {throttled()}  (0x0 = ok; anything else means undervoltage or heat, results are too low)")


if __name__ == "__main__":
    main()
