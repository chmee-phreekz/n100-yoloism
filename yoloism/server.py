"""Detection loop + websocket/HTTP server.

    python -m yoloism --source 0                       # pose, default model for this machine
    python -m yoloism --source 0 --task detect         # 80 COCO object classes
    python -m yoloism --source 0 --task detect --classes "person,cell phone"
    python -m yoloism --source 0 --model models/openvino/yolo11n-pose_960x544 --device GPU

Endpoints (default port 8765):
    ws://<pi>:8765/ws     detection stream (JSON, see README)
    http://<pi>:8765/     files from web/ (analysis page)
    http://<pi>:8765/stats  current stats as JSON
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import threading
import time
from collections import deque

import cv2
from aiohttp import WSMsgType, web

from . import protocol
from .camera import FrameSource, parse_source
from .pose import Detector, default_model
from .tracker import Tracker

log = logging.getLogger("yoloism")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Rate:
    """Events per second over a sliding window."""

    def __init__(self, window: float = 2.0):
        self.window = window
        self.times: deque[float] = deque()

    def tick(self, t: float) -> None:
        self.times.append(t)
        while self.times and t - self.times[0] > self.window:
            self.times.popleft()

    def value(self) -> float:
        if len(self.times) < 2:
            return 0.0
        span = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / span if span > 0 else 0.0


class Pipeline(threading.Thread):
    """Runs capture -> detect -> track in a worker thread and hands results to asyncio."""

    def __init__(self, args, loop: asyncio.AbstractEventLoop, publish):
        super().__init__(name="pipeline", daemon=True)
        self.args = args
        self.loop = loop
        self.publish = publish
        self.stop_event = threading.Event()
        self.source = FrameSource(parse_source(args.source), args.width, args.height, args.fps)
        self.detector = Detector(args.model, threads=args.threads, conf=args.conf, iou=args.iou,
                                 device=args.device, classes=args.classes)
        self.tracker = Tracker(smooth=not args.no_smooth, min_cutoff=args.min_cutoff, beta=args.beta)
        self.det_rate = Rate()
        self.stats: dict = {}
        log.info("source %s %dx%d @ %.1f fps, model %s, input %dx%d, %d threads",
                 args.source, self.source.width, self.source.height, self.source.fps,
                 self.detector.name, self.detector.input_w, self.detector.input_h, args.threads)

    def hello(self) -> dict:
        return protocol.hello(self.detector.name, self.source.width, self.source.height,
                              self.detector.task, self.detector.names)

    def run(self) -> None:
        grab_start = self.source.grabbed_frames
        t_start = time.monotonic()
        while not self.stop_event.is_set():
            item = self.source.read()
            if item is None:
                continue
            seq, ts, frame = item
            t0 = time.perf_counter()
            dets = self.detector.detect(frame)
            tracks = self.tracker.update(dets, time.monotonic())
            total_ms = (time.perf_counter() - t0) * 1000.0
            now = time.monotonic()
            self.det_rate.tick(now)
            cam_fps = (self.source.grabbed_frames - grab_start) / max(now - t_start, 1e-6)
            self.stats = {
                "det_fps": round(self.det_rate.value(), 2),
                "cam_fps": round(cam_fps, 1),
                "infer_ms": round(self.detector.last_infer_ms, 1),
                "total_ms": round(total_ms, 1),
                "latency_ms": round((time.time() - ts) * 1000.0, 1),
            }
            msg = protocol.frame(seq, ts, frame.shape[1], frame.shape[0], tracks, self.stats)
            self.loop.call_soon_threadsafe(self.publish, json.dumps(msg, separators=(",", ":")), frame)

    def close(self) -> None:
        self.stop_event.set()
        self.join(timeout=2.0)
        self.source.close()


def build_app(args) -> web.Application:
    app = web.Application()
    # ws -> {"transport": ..., "video": None | (width, quality)}
    clients: dict[web.WebSocketResponse, dict] = {}

    def writable(ws: web.WebSocketResponse, state: dict) -> bool:
        if ws.closed:
            clients.pop(ws, None)
            return False
        # Drop frames for slow clients instead of queueing up latency.
        transport = state["transport"]
        return transport is None or transport.get_write_buffer_size() <= 256 * 1024

    def encode_jpeg(frame, width: int, quality: int) -> bytes:
        h, w = frame.shape[:2]
        if width < w:
            frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else b""

    async def send_with_video(text: str, frame, settings: tuple[int, int], targets: list) -> None:
        # Encoding runs in a worker thread, so detection and the plain JSON clients never wait for it.
        jpeg = await asyncio.get_running_loop().run_in_executor(None, encode_jpeg, frame, *settings)
        for ws in targets:
            if ws.closed:
                continue
            try:
                await ws.send_bytes(jpeg)  # the image always arrives right before its JSON frame
                await ws.send_str(text)
            except ConnectionResetError:
                pass

    encoding: set[tuple[int, int]] = set()

    def publish(text: str, frame=None) -> None:
        video_groups: dict[tuple[int, int], list] = {}
        for ws, state in list(clients.items()):
            if not writable(ws, state):
                continue
            if state["video"] and frame is not None:
                video_groups.setdefault(state["video"], []).append(ws)
            else:
                asyncio.ensure_future(ws.send_str(text))
        for settings, targets in video_groups.items():
            if settings in encoding:
                # Previous image still encoding: skip this frame for video viewers to keep order.
                continue
            encoding.add(settings)
            task = asyncio.ensure_future(send_with_video(text, frame, settings, targets))
            task.add_done_callback(lambda _t, s=settings: encoding.discard(s))

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10.0)
        await ws.prepare(request)
        await ws.send_str(json.dumps(app["pipeline"].hello()))
        clients[ws] = {"transport": request.transport, "video": None}
        log.info("client connected: %s (%d total)", request.remote, len(clients))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    break
                if msg.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                    except ValueError:
                        continue
                    if cmd.get("type") == "video" and ws in clients:
                        if cmd.get("enabled"):
                            width = max(160, min(int(cmd.get("width", 640)), 1920))
                            quality = max(30, min(int(cmd.get("quality", 70)), 95))
                            clients[ws]["video"] = (width, quality)
                        else:
                            clients[ws]["video"] = None
                        log.info("client %s video: %s", request.remote, clients[ws]["video"])
        finally:
            clients.pop(ws, None)
            log.info("client left: %s (%d total)", request.remote, len(clients))
        return ws

    async def stats_handler(request: web.Request) -> web.Response:
        p = app["pipeline"]
        return web.json_response({"model": p.detector.name, "clients": len(clients), **p.stats})

    async def index_handler(request: web.Request) -> web.StreamResponse:
        index = os.path.join(args.web, "index.html")
        if os.path.exists(index):
            return web.FileResponse(index)
        return web.Response(text="yoloism running. Websocket: /ws, stats: /stats\n")

    async def on_startup(app: web.Application) -> None:
        pipeline = Pipeline(args, asyncio.get_running_loop(), publish)
        app["pipeline"] = pipeline
        pipeline.start()

    async def on_cleanup(app: web.Application) -> None:
        for ws in list(clients):
            await ws.close()
        app["pipeline"].close()

    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/stats", stats_handler)
    app.router.add_get("/", index_handler)
    if os.path.isdir(args.web):
        app.router.add_static("/", args.web, show_index=False)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pose detection on a Raspberry Pi, streamed over websocket.")
    p.add_argument("--source", default="0", help="camera index, /dev/videoN, video file or image (default 0)")
    p.add_argument("--width", type=int, default=1280, help="requested camera width (default 1280)")
    p.add_argument("--height", type=int, default=720, help="requested camera height (default 720)")
    p.add_argument("--fps", type=int, default=30, help="requested camera fps (default 30)")
    p.add_argument("--task", choices=["pose", "detect"], default="pose",
                   help="pose: people with 17 keypoints; detect: 80 object classes (default pose)")
    p.add_argument("--classes", type=lambda v: [c.strip() for c in v.split(",") if c.strip()], default=None,
                   help="only send these classes, comma separated, e.g. 'person,cell phone'")
    p.add_argument("--model", default=None,
                   help="model directory under models/ncnn or models/openvino "
                        "(default for --task: OpenVINO 640x384 on Intel, NCNN 320x192 on the Pi)")
    p.add_argument("--device", default="GPU",
                   help="OpenVINO device: GPU (iGPU), CPU or AUTO (default GPU; ignored for NCNN)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for inference (N100 and Pi have 4 cores)")
    p.add_argument("--conf", type=float, default=0.4, help="minimum detection confidence")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--no-smooth", action="store_true", help="send raw positions, no One-Euro filter")
    p.add_argument("--min-cutoff", type=float, default=1.0, help="One-Euro: lower = smoother when still")
    p.add_argument("--beta", type=float, default=0.05, help="One-Euro: higher = less lag when moving")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--web", default=os.path.join(ROOT, "web"), help="directory served over HTTP")
    args = p.parse_args(argv)
    args.model = args.model or default_model(ROOT, args.task)
    return args


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    web.run_app(build_app(args), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
