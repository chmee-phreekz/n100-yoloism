"""Frame source that always hands out the newest frame.

A background thread keeps calling ``grab()`` so the V4L2 queue never fills
up with stale frames. Decoding (``retrieve()``) only happens when the
detector actually asks for a frame. On a Pi 3B this matters: decoding every
MJPEG frame of a 60 fps stream would burn a whole CPU core for nothing.

The source can also be a video file or an image, which is handy for testing
without a webcam. Files are played in a loop at their native frame rate.
"""

from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np


class FrameSource:
    def __init__(self, source: str | int = 0, width: int = 1280, height: int = 720,
                 fps: int = 30, fourcc: str = "MJPG"):
        self.source = source
        self._is_image = isinstance(source, str) and source.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp"))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._grab_count = 0
        self._last_grab_seq = 0
        self._last_read_seq = -1
        self._image: np.ndarray | None = None
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

        if self._is_image:
            self._image = cv2.imread(source)
            if self._image is None:
                raise RuntimeError(f"cannot read image {source}")
            self.width, self.height = self._image.shape[1], self._image.shape[0]
            self.fps = 0.0
            return

        is_device = isinstance(source, int) or (isinstance(source, str) and source.startswith("/dev/"))
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2) if is_device else cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        if is_device:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._is_file = not is_device
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._thread = threading.Thread(target=self._grab_loop, name="grabber", daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        period = 1.0 / self.fps if self._is_file and self.fps > 0 else 0.0
        next_t = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                ok = self._cap.grab()
                if not ok and self._is_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok = self._cap.grab()
                if ok:
                    self._grab_count += 1
                    self._last_grab_seq = self._grab_count
            if not ok:
                time.sleep(0.05)
                continue
            if period:
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.monotonic()

    def read(self, timeout: float = 1.0) -> tuple[int, float, np.ndarray] | None:
        """Return (frame_seq, capture_time, bgr_image) of the newest frame.

        Blocks until a frame newer than the last returned one is available.
        """
        if self._is_image:
            self._last_read_seq += 1
            return self._last_read_seq, time.time(), self._image
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop.is_set():
            with self._lock:
                if self._last_grab_seq != self._last_read_seq:
                    seq = self._last_grab_seq
                    ts = time.time()
                    ok, frame = self._cap.retrieve()
                    if ok:
                        self._last_read_seq = seq
                        return seq, ts, frame
            time.sleep(0.002)
        return None

    @property
    def grabbed_frames(self) -> int:
        return self._grab_count

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


def parse_source(value: str) -> str | int:
    """'0' -> 0 (camera index), anything else stays a path."""
    if value.isdigit():
        return int(value)
    if not value.startswith("/dev/") and not os.path.exists(value):
        raise FileNotFoundError(value)
    return value
