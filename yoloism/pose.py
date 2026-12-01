"""YOLO11 pose detection running on NCNN.

The models in ``models/`` were exported with a 16:9-ish input (e.g. 320x192)
so no compute is wasted on letterbox bars for a widescreen webcam.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import cv2
import ncnn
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
    """Read (width, height) from the 'WxH' suffix of the model directory."""
    suffix = os.path.basename(os.path.normpath(model_dir)).rsplit("_", 1)[-1]
    w, h = suffix.lower().split("x")
    return int(w), int(h)


class PoseDetector:
    def __init__(self, model_dir: str, threads: int = 4, conf: float = 0.4, iou: float = 0.5):
        self.input_w, self.input_h = model_input_size(model_dir)
        self.conf_thres = conf
        self.iou_thres = iou
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = False
        if self.net.load_param(os.path.join(model_dir, "model.ncnn.param")) != 0:
            raise RuntimeError(f"cannot load {model_dir}/model.ncnn.param")
        if self.net.load_model(os.path.join(model_dir, "model.ncnn.bin")) != 0:
            raise RuntimeError(f"cannot load {model_dir}/model.ncnn.bin")
        self.name = os.path.basename(os.path.normpath(model_dir))
        self.last_infer_ms = 0.0

    def _preprocess(self, bgr: np.ndarray) -> tuple[ncnn.Mat, float, int, int]:
        h, w = bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        mat = ncnn.Mat.from_pixels_resize(bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, w, h, nw, nh)
        pad_x = (self.input_w - nw) // 2
        pad_y = (self.input_h - nh) // 2
        padded = ncnn.copy_make_border(mat, pad_y, self.input_h - nh - pad_y,
                                       pad_x, self.input_w - nw - pad_x,
                                       ncnn.BorderType.BORDER_CONSTANT, 114.0)
        padded.substract_mean_normalize([], [1 / 255.0] * 3)
        return padded, scale, pad_x, pad_y

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        mat, scale, pad_x, pad_y = self._preprocess(bgr)
        t0 = time.perf_counter()
        with self.net.create_extractor() as ex:
            ex.input("in0", mat)
            _, out = ex.extract("out0")
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        pred = np.array(out).T  # (N, 56): cx, cy, w, h, conf, 17 * (x, y, v)

        scores = pred[:, 4]
        keep = scores > self.conf_thres
        if not np.any(keep):
            return []
        pred = pred[keep]
        scores = scores[keep]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes_xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), self.conf_thres, self.iou_thres)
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
            k = pred[i, 5:].reshape(17, 3).copy()
            k[:, 0] = (k[:, 0] - pad_x) / scale
            k[:, 1] = (k[:, 1] - pad_y) / scale
            results.append(Detection("person", float(scores[i]), box, k))
        return results
