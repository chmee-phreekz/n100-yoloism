"""Websocket message format. See README.md for the documented schema."""

from __future__ import annotations

from .pose import KEYPOINT_NAMES, SKELETON
from .tracker import Track

PROTOCOL_VERSION = 1


def hello(model: str, src_w: int, src_h: int, task: str = "pose", classes: list[str] | None = None) -> dict:
    msg = {
        "type": "hello",
        "version": PROTOCOL_VERSION,
        "model": model,
        "task": task,
        "classes": classes or ["person"],
        "source": {"w": src_w, "h": src_h},
    }
    if task == "pose":
        msg["keypoints"] = KEYPOINT_NAMES
        msg["skeleton"] = SKELETON
    return msg


def frame(seq: int, ts: float, src_w: int, src_h: int, tracks: list[Track], stats: dict) -> dict:
    objects = []
    for tr in tracks:
        x1, y1, x2, y2 = (float(v) for v in tr.box)
        obj = {
            "id": tr.id,
            "cls": tr.det.cls,
            "conf": round(tr.det.conf, 3),
            "cx": round((x1 + x2) / 2 / src_w, 4),
            "cy": round((y1 + y2) / 2 / src_h, 4),
            "w": round((x2 - x1) / src_w, 4),
            "h": round((y2 - y1) / src_h, 4),
        }
        if len(tr.kpts):
            obj["kpts"] = [[round(float(x) / src_w, 4), round(float(y) / src_h, 4), round(float(c), 3)]
                           for x, y, c in tr.kpts]
        objects.append(obj)
    return {"type": "frame", "seq": seq, "ts": round(ts, 3), "stats": stats, "objects": objects}
