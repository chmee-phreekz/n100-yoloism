"""YOLO11 object detection and pose estimation with NCNN (Raspberry Pi, ARM) or OpenVINO (Intel CPU/iGPU).

The models in ``models/`` were exported with a 16:9-ish input (e.g. 320x192)
so no compute is wasted on letterbox bars for a widescreen webcam.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

import cv2
try:
    import ncnn
except ImportError:  # OpenVINO-only install
    ncnn = None
import numpy as np

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Pairs of keypoint indices that make up the skeleton (for drawing).
SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]


@dataclass
class Detection:
    cls: str
    conf: float
    box: np.ndarray            # x1, y1, x2, y2 in source pixels
    kpts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # (17, 3): x, y, conf


def model_input_size(model_dir: str) -> tuple[int, int]:
    """(width, height) of the network input, from metadata.yaml or the 'WxH' dir suffix."""
    meta = os.path.join(model_dir, "metadata.yaml")
    if os.path.exists(meta):
        with open(meta) as f:
            lines = [ln.strip() for ln in f]
        if "imgsz:" in lines:
            i = lines.index("imgsz:")
            h, w = int(lines[i + 1].lstrip("- ")), int(lines[i + 2].lstrip("- "))
            return w, h
    suffix = os.path.basename(os.path.normpath(model_dir)).rsplit("_", 1)[-1]
    w, h = suffix.lower().split("x")
    return int(w), int(h)


def default_model(root: str, task: str = "pose") -> str:
    """OpenVINO 640x384 on Intel machines, NCNN 320x192 everywhere else (e.g. Raspberry Pi)."""
    import platform
    name = "yolo11n-pose" if task == "pose" else "yolo11n"
    if platform.machine().lower() in ("x86_64", "amd64"):
        try:
            import openvino  # noqa: F401
            return os.path.join(root, "models", "openvino", f"{name}_640x384")
        except ImportError:
            pass
    return os.path.join(root, "models", "ncnn", f"{name}_320x192")


def model_backend(model_dir: str) -> str:
    if os.path.exists(os.path.join(model_dir, "model.ncnn.param")):
        return "ncnn"
    if os.path.exists(os.path.join(model_dir, "model.xml")):
        return "openvino"
    raise RuntimeError(f"no NCNN or OpenVINO model in {model_dir}")


def letterbox_params(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[float, int, int, int, int]:
    scale = min(dst_w / src_w, dst_h / src_h)
    nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
    return scale, nw, nh, (dst_w - nw) // 2, (dst_h - nh) // 2


class NcnnBackend:
    """ARM-optimized; used on the Raspberry Pi. Also runs on x86 CPUs."""

    def __init__(self, model_dir: str, input_w: int, input_h: int, threads: int):
        self.input_w, self.input_h = input_w, input_h
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = False
        if self.net.load_param(os.path.join(model_dir, "model.ncnn.param")) != 0:
            raise RuntimeError(f"cannot load {model_dir}/model.ncnn.param")
        if self.net.load_model(os.path.join(model_dir, "model.ncnn.bin")) != 0:
            raise RuntimeError(f"cannot load {model_dir}/model.ncnn.bin")
        self.device = "cpu"

    def infer(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int, float]:
        h, w = bgr.shape[:2]
        scale, nw, nh, pad_x, pad_y = letterbox_params(w, h, self.input_w, self.input_h)
        mat = ncnn.Mat.from_pixels_resize(bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, w, h, nw, nh)
        padded = ncnn.copy_make_border(mat, pad_y, self.input_h - nh - pad_y,
                                       pad_x, self.input_w - nw - pad_x,
                                       ncnn.BorderType.BORDER_CONSTANT, 114.0)
        padded.substract_mean_normalize([], [1 / 255.0] * 3)
        t0 = time.perf_counter()
        with self.net.create_extractor() as ex:
            ex.input("in0", padded)
            _, out = ex.extract("out0")
        ms = (time.perf_counter() - t0) * 1000.0
        return np.array(out), scale, pad_x, pad_y, ms


class OpenVinoBackend:
    """Intel CPUs and iGPUs (e.g. N100). Color conversion and scaling to 0..1 run inside the model."""

    def __init__(self, model_dir: str, input_w: int, input_h: int, threads: int, device: str):
        import openvino as ov
        from openvino.preprocess import PrePostProcessor, ColorFormat

        self.input_w, self.input_h = input_w, input_h
        core = ov.Core()
        cache = os.path.join(os.path.expanduser("~"), ".cache", "yoloism-ov")
        os.makedirs(cache, exist_ok=True)
        core.set_property({"CACHE_DIR": cache})  # GPU kernels compile once, later starts are fast
        device = device.upper()
        if device == "GPU" and not any(d.startswith("GPU") for d in core.available_devices):
            logging.getLogger("yoloism").warning(
                "OpenVINO sees no GPU (devices: %s), falling back to CPU. "
                "Check the Intel compute driver and the 'render' group.", core.available_devices)
            device = "CPU"
        model = core.read_model(os.path.join(model_dir, "model.xml"))
        ppp = PrePostProcessor(model)
        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")) \
            .set_color_format(ColorFormat.BGR)
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
        model = ppp.build()
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if device.upper().startswith("CPU") and threads > 0:
            config["INFERENCE_NUM_THREADS"] = threads
        self.compiled = core.compile_model(model, device, config)
        self.request = self.compiled.create_infer_request()
        try:
            self.device = ",".join(self.compiled.get_property("EXECUTION_DEVICES"))
        except Exception:
            self.device = device
        self._canvas = np.full((1, input_h, input_w, 3), 114, np.uint8)

    def infer(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int, float]:
        h, w = bgr.shape[:2]
        scale, nw, nh, pad_x, pad_y = letterbox_params(w, h, self.input_w, self.input_h)
        self._canvas[0, pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        t0 = time.perf_counter()
        self.request.infer({0: self._canvas})
        ms = (time.perf_counter() - t0) * 1000.0
        return self.request.get_output_tensor(0).data[0].copy(), scale, pad_x, pad_y, ms


def read_metadata(model_dir: str) -> dict:
    """Minimal reader for the Ultralytics metadata.yaml (task, class names, keypoint shape)."""
    meta = {"task": "pose", "names": {0: "person"}}
    path = os.path.join(model_dir, "metadata.yaml")
    if not os.path.exists(path):
        return meta
    names, section = {}, None
    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.startswith(" "):
                section = line.split(":", 1)[0]
                if section == "task":
                    meta["task"] = line.split(":", 1)[1].strip()
            elif section == "names" and ":" in line:
                k, v = line.strip().split(":", 1)
                names[int(k)] = v.strip().strip("'\"")
    if names:
        meta["names"] = names
    return meta


class Detector:
    """YOLO11 detection (80 COCO classes) or pose (person + 17 keypoints), chosen by the model."""

    def __init__(self, model_dir: str, threads: int = 4, conf: float = 0.4, iou: float = 0.5,
                 device: str = "CPU", classes: list[str] | None = None):
        self.input_w, self.input_h = model_input_size(model_dir)
        meta = read_metadata(model_dir)
        self.task = meta["task"]
        if self.task not in ("pose", "detect"):
            raise RuntimeError(f"unsupported task {self.task!r} in {model_dir}")
        self.names = [meta["names"][i] for i in sorted(meta["names"])]
        self.conf_thres = conf
        self.iou_thres = iou
        self.class_filter: set[int] | None = None
        if classes:
            unknown = [c for c in classes if c not in self.names]
            if unknown:
                raise ValueError(f"unknown classes {unknown}; available: {', '.join(self.names)}")
            self.class_filter = {self.names.index(c) for c in classes}
        self.backend_name = model_backend(model_dir)
        if self.backend_name == "ncnn":
            self.backend = NcnnBackend(model_dir, self.input_w, self.input_h, threads)
        else:
            self.backend = OpenVinoBackend(model_dir, self.input_w, self.input_h, threads, device)
        self.name = f"{os.path.basename(os.path.normpath(model_dir))} ({self.backend_name}/{self.backend.device})"
        self.last_infer_ms = 0.0

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        out, scale, pad_x, pad_y, self.last_infer_ms = self.backend.infer(bgr)
        pred = out.T  # pose: (N, 56) = box, conf, 17*(x, y, v); detect: (N, 4 + classes)

        if self.task == "pose":
            scores = pred[:, 4]
            cls_ids = np.zeros(len(pred), np.int32)
        else:
            cls_scores = pred[:, 4:4 + len(self.names)]
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores[np.arange(len(pred)), cls_ids]
        keep = scores > self.conf_thres
        if self.class_filter is not None:
            keep &= np.isin(cls_ids, list(self.class_filter))
        if not np.any(keep):
            return []
        pred, scores, cls_ids = pred[keep], scores[keep], cls_ids[keep]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes_xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
        # NMS per class, so a person does not suppress the microphone in their hand.
        idx = cv2.dnn.NMSBoxesBatched(boxes_xywh.tolist(), scores.tolist(), cls_ids.tolist(),
                                      self.conf_thres, self.iou_thres)
        if len(idx) == 0:
            return []
        idx = np.array(idx).reshape(-1)

        src_h, src_w = bgr.shape[:2]
        results = []
        for i in idx:
            x1, y1, w_, h_ = boxes_xywh[i]
            box = np.array([x1, y1, x1 + w_, y1 + h_], np.float32)
            box[[0, 2]] = np.clip((box[[0, 2]] - pad_x) / scale, 0, src_w)
            box[[1, 3]] = np.clip((box[[1, 3]] - pad_y) / scale, 0, src_h)
            det = Detection(self.names[cls_ids[i]], float(scores[i]), box)
            if self.task == "pose":
                k = pred[i, 5:].reshape(17, 3).copy()
                k[:, 0] = (k[:, 0] - pad_x) / scale
                k[:, 1] = (k[:, 1] - pad_y) / scale
                det.kpts = k
            results.append(det)
        return results


PoseDetector = Detector  # backwards compatible name
