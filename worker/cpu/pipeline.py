"""CPU worker: the same pipeline-group interface as the DeepStream worker, but it runs on a plain CPU server.

Used when ``COMPUTE_MODE=cpu`` (no NVIDIA GPU). It is much slower than DeepStream, so it only suits a few streams:

    stream ──OpenCV/FFmpeg──▶ frame (at CPU_PROCESS_FPS) ──▶ ONNX Runtime (CPU) ──▶ tracker ──▶ boxes
                                                                         └─▶ Kafka detection events
    annotated frame ──▶ ffmpeg (libx264) ──RTSP──▶ MediaMTX ──▶ HLS / WebRTC

What it supports: primary detector models (the YOLO models with the decoded ``[B, N, 6]`` output), every tracker
(the GPU trackers NvDCF / NvSORT / IOU / NvDeepSORT are replaced by ByteTrack), class filters, confidence / IoU.
What it does not: secondary models (posture / Re-ID) - they are skipped with a warning.
"""
from __future__ import annotations

import logging
import os
import posixpath
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from app.core.security import inject_credentials
from app.core.trackers import is_python_tracker
from worker.pipeline.events import EventEmitter, FrameResult, ObjectResult, SourceStats
from worker.tracking import make_tracker

log = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    def __init__(self, msg: str, model_id: str | None = None, model_version_id: int | None = None):
        super().__init__(msg)
        self.model_id = model_id
        self.model_version_id = model_version_id


# --------------------------------------------------------------------------- event loop (replaces GLib)
class _Loop:
    """Tiny stand-in for the GLib main loop the runner uses: idle callbacks, repeating timers, run()/quit()."""

    def __init__(self) -> None:
        self.calls: queue.Queue = queue.Queue()
        self.timers: list[list] = []  # [next_due, interval_s, fn]
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    def idle_add(self, fn: Callable, *args) -> int:
        self.calls.put((fn, args))
        return 1

    def timeout_add(self, ms: int, fn: Callable, *args) -> int:
        with self.lock:
            self.timers.append([time.monotonic() + ms / 1000.0, ms / 1000.0, fn, args])
        return 1

    def run(self) -> None:
        while not self.stopped.is_set():
            try:
                fn, args = self.calls.get(timeout=0.1)
                try:
                    fn(*args)
                except Exception:
                    log.exception("callback failed")
            except queue.Empty:
                pass
            now = time.monotonic()
            with self.lock:
                due = [t for t in self.timers if t[0] <= now]
            for t in due:
                try:
                    keep = t[2](*t[3])
                except Exception:
                    log.exception("timer failed")
                    keep = True
                with self.lock:
                    if keep:
                        t[0] = now + t[1]
                    elif t in self.timers:
                        self.timers.remove(t)

    def quit(self) -> None:
        self.stopped.set()


_LOOP = _Loop()


class GLib:  # the runner only uses these two
    idle_add = staticmethod(_LOOP.idle_add)
    timeout_add = staticmethod(_LOOP.timeout_add)


# --------------------------------------------------------------------------- detector (ONNX Runtime)
class Detector:
    """One ONNX detector shared by every source of the worker. Frames from several sources are batched together,
    because the registered models have a fixed batch size (2)."""

    def __init__(self, stage: dict[str, Any], repo: str, threads: int) -> None:
        import onnxruntime as ort

        self.stage = stage
        self.model_id = stage["model_id"]
        self.gie_id = stage["gie_unique_id"]
        self.labels = list(stage.get("labels") or [])
        path = stage.get("onnx_file") or ""
        path = path if os.path.isabs(path) else posixpath.join(repo, path)
        if not os.path.exists(path):
            raise PipelineError(f"model file not found: {path}", stage["model_id"], stage.get("model_version_id"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or (os.cpu_count() or 2)
        opts.inter_op_num_threads = 1
        try:
            self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        except Exception as e:
            raise PipelineError(f"cannot load {path}: {e}", stage["model_id"], stage.get("model_version_id")) from e
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.in_h, self.in_w = int(inp.shape[2]), int(inp.shape[3])
        self.batch = int(inp.shape[0]) if isinstance(inp.shape[0], int) else 1
        props = stage.get("nvinfer_properties") or {}
        attrs = (stage.get("class_attrs") or {}).get("all", {})
        self.conf = float(stage.get("conf_threshold") or attrs.get("pre-cluster-threshold") or 0.25)
        self.iou = float(stage.get("iou_threshold") or attrs.get("nms-iou-threshold") or 0.45)
        self.topk = int(attrs.get("topk") or 300)
        n_cls = int(props.get("num-detected-classes") or len(self.labels) or 80)
        keep = set(range(n_cls))
        drop = props.get("filter-out-class-ids")
        if isinstance(drop, str):
            keep -= {int(x) for x in drop.replace(",", ";").split(";") if x.strip().isdigit()}
        elif isinstance(drop, (list, tuple)):
            keep -= {int(x) for x in drop}
        if stage.get("detect_class_ids"):
            keep = set(int(c) for c in stage["detect_class_ids"])
        self.keep = np.array(sorted(keep), dtype=np.int64)
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"infer-{self.model_id}")
        self._thread.start()

    # -- pre / post processing
    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = min(self.in_w / w, self.in_h / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        px, py = (self.in_w - nw) // 2, (self.in_h - nh) // 2
        canvas[py:py + nh, px:px + nw] = resized
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return x.transpose(2, 0, 1), r, px, py

    def _decode(self, out: np.ndarray, r: float, px: int, py: int, w: int, h: int):
        """out: [N, 6] = x1, y1, x2, y2, score, class in network pixels -> boxes in the original frame."""
        m = (out[:, 4] >= self.conf) & np.isin(out[:, 5].astype(np.int64), self.keep)
        out = out[m]
        if len(out) == 0:
            return []
        boxes = out[:, :4].copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), out[:, 4].tolist(), self.conf, self.iou)
        idx = np.array(idx).reshape(-1)[: self.topk]
        return [(boxes[i], float(out[i, 4]), int(out[i, 5])) for i in idx if xywh[i, 2] > 1 and xywh[i, 3] > 1]

    # -- batching thread
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            items = [first]
            deadline = time.monotonic() + 0.02  # wait a moment for a second source to fill the batch
            while len(items) < self.batch:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    items.append(self._q.get(timeout=left))
                except queue.Empty:
                    break
            try:
                prep = [self._letterbox(it[0]) for it in items]
                x = np.stack([p[0] for p in prep] + [prep[0][0]] * (self.batch - len(prep)))
                out = self.sess.run(None, {self.input_name: x})[0]
                for k, it in enumerate(items):
                    img = it[0]
                    _, r, px, py = prep[k]
                    it[1].put(self._decode(out[k], r, px, py, img.shape[1], img.shape[0]))
            except Exception as e:  # never kill the thread: tell every waiting source
                log.exception("inference failed")
                for it in items:
                    it[1].put(e)

    def detect(self, frame: np.ndarray, timeout: float = 30.0):
        reply: queue.Queue = queue.Queue(maxsize=1)
        self._q.put((frame, reply))
        res = reply.get(timeout=timeout)
        if isinstance(res, Exception):
            raise res
        return res

    def close(self) -> None:
        self._stop.set()


# --------------------------------------------------------------------------- one source
PALETTE = [(60, 200, 60), (0, 160, 255), (255, 120, 40), (200, 60, 200), (60, 220, 220), (90, 90, 255)]


class _Publisher:
    """Pushes annotated frames to MediaMTX through an ffmpeg process. When no new frame arrives for a while (a slow
    detector, an HLS stream that is fetching its next segment) the last frame is sent again, otherwise MediaMTX
    closes the publisher after 10 s without data and every viewer loses the stream."""

    REPEAT_AFTER_S = 1.0

    def __init__(self, start: Callable[[int, int], subprocess.Popen]) -> None:
        self._start = start
        self.proc: subprocess.Popen | None = None
        self.last: bytes | None = None
        self.size: tuple[int, int] = (0, 0)
        self.sent_at = 0.0
        self.lock = threading.Lock()
        self.closed = threading.Event()
        threading.Thread(target=self._keepalive, daemon=True, name="publisher-keepalive").start()

    def _write(self, data: bytes) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = self._start(*self.size)
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
            self.sent_at = time.monotonic()
        except (BrokenPipeError, OSError, ValueError):
            self.proc = None

    def send(self, frame: np.ndarray) -> None:
        with self.lock:
            self.size = (frame.shape[1], frame.shape[0])
            self.last = frame.tobytes()
            self._write(self.last)

    def _keepalive(self) -> None:
        while not self.closed.wait(0.5):
            with self.lock:
                if self.last is not None and time.monotonic() - self.sent_at > self.REPEAT_AFTER_S:
                    self._write(self.last)

    def close(self) -> None:
        self.closed.set()
        with self.lock:
            if self.proc is not None:
                try:
                    self.proc.stdin.close()
                    self.proc.terminate()
                except Exception:
                    pass
                self.proc = None


@dataclass
class SourceSlot:
    index: int
    camera_id: str
    spec: dict[str, Any]
    status: str = "STARTING"
    reason: str | None = None
    stats: SourceStats | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class PipelineGroup:
    def __init__(self, spec: dict[str, Any], settings, *, decrypt: Callable[[str | None], str | None],
                 emitter: EventEmitter, on_event: Callable[[str, dict[str, Any]], None], config_dir: str):
        self.spec = spec
        self.s = settings
        self.decrypt = decrypt
        self.emitter = emitter
        self.on_event = on_event
        self.capacity = int(spec["capacity"])
        self.plan = spec["plan"]
        self.slots: dict[int, SourceSlot] = {}
        self.by_camera: dict[str, SourceSlot] = {}
        self.lock = threading.RLock()
        self.fatal: PipelineError | None = None
        self.process_fps = max(0.5, float(settings.cpu_process_fps))
        self.detectors: list[Detector] = []
        for st in self.plan["stages"]:
            if st["process_mode"] != 1:
                log.warning("CPU mode: secondary model '%s' is skipped", st["model_id"])
                on_event("MODEL_SKIPPED", {"model_id": st["model_id"], "reason": "secondary models need the GPU worker"})
                continue
            if st["task"] != "detector":
                continue
            self.detectors.append(Detector(st, settings.model_repository_dir, settings.cpu_threads))
        if not self.detectors:
            raise PipelineError("no primary detector model in this plan (CPU mode supports detectors only)")

    # ------------------------------------------------------------- sources
    def _free_index(self) -> int:
        for i in range(self.capacity):
            if i not in self.slots:
                return i
        raise PipelineError("worker is at capacity")

    def add_source(self, src: dict[str, Any]) -> None:
        with self.lock:
            cam = src["camera_id"]
            if cam in self.by_camera:
                return
            slot = SourceSlot(self._free_index(), cam, src, stats=SourceStats(max(1, int(round(self.process_fps)))))
            self.slots[slot.index] = slot
            self.by_camera[cam] = slot
            slot.thread = threading.Thread(target=self._run_source, args=(slot,), daemon=True, name=f"src-{cam}")
            slot.thread.start()
            self.on_event("SOURCE_ADDED", {"camera_id": cam, "source_index": slot.index})

    def remove_source(self, camera_id: str, reason: str = "removed", readd: bool = False) -> None:
        with self.lock:
            slot = self.by_camera.pop(camera_id, None)
            if slot is None:
                if not readd:
                    self.on_event("SOURCE_REMOVED", {"camera_id": camera_id, "reason": "not present"})
                return
            self.slots.pop(slot.index, None)
        slot.stop.set()
        self.emitter.forget_camera(camera_id)
        self.on_event("SOURCE_REMOVED", {"camera_id": camera_id, "reason": reason})

    # ------------------------------------------------------------- the per-source loop
    def _open(self, slot: SourceSlot):
        src = slot.spec
        uri = inject_credentials(src["uri"], self.decrypt(src.get("username_enc")), self.decrypt(src.get("password_enc")))
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(uri, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                                                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
        return cap if cap.isOpened() else None

    def _start_encoder(self, slot: SourceSlot, w: int, h: int):
        url = f"{self.s.mediamtx_rtsp_push_url}/{slot.spec['output_path']}"
        if self.s.mediamtx_publish_token:
            url = inject_credentials(url, "worker", self.s.mediamtx_publish_token)
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-use_wallclock_as_timestamps", "1", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast",
               "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-g", str(int(self.process_fps * 2) or 10), "-bf", "0",
               "-f", "rtsp", "-rtsp_transport", "tcp", url]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _draw(self, frame: np.ndarray, objs: list[ObjectResult]) -> np.ndarray:
        out = frame
        width = self.s.cpu_output_width
        scale = 1.0
        if width and frame.shape[1] > width:
            scale = width / frame.shape[1]
            out = cv2.resize(frame, (width - width % 2, int(frame.shape[0] * scale) // 2 * 2))
        else:
            out = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2].copy()
        for o in objs:
            x1, y1 = int(o.left * scale), int(o.top * scale)
            x2, y2 = int((o.left + o.width) * scale), int((o.top + o.height) * scale)
            color = PALETTE[(o.tracker_id or o.class_id) % len(PALETTE)]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            tid = f" {o.tracker_id}" if o.tracker_id else ""
            text = f"{o.label or o.class_id}{tid} {o.confidence:.2f}"
            cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return out

    def _run_source(self, slot: SourceSlot) -> None:
        cam = slot.camera_id
        det = self.detectors[0]  # the primary detector of the plan
        interval = max(0, int(self.plan.get("detection_interval") or 0))
        tracker = None
        if self.plan.get("tracking_enabled"):
            name = self.plan.get("tracker_type")
            tracker = make_tracker(name if is_python_tracker(name) else "ByteTrack")
        publisher = _Publisher(lambda w, h: self._start_encoder(slot, w, h)) if slot.spec.get("annotated_output") else None
        frame_num = processed = 0
        objs: list[ObjectResult] = []
        backoff = 2.0
        while not slot.stop.is_set():
            cap = self._open(slot)
            if cap is None:
                slot.status, slot.reason = "RECONNECTING", "cannot open the stream"
                if slot.stop.wait(backoff):
                    break
                backoff = min(30.0, backoff * 1.5)
                continue
            backoff = 2.0
            last_proc = 0.0
            try:
                while not slot.stop.is_set():
                    if not cap.grab():
                        slot.status, slot.reason = "RECONNECTING", "stream ended or stalled"
                        break
                    now = time.monotonic()
                    if now - last_proc < 1.0 / self.process_fps:
                        continue  # keep reading (stay real-time) but only process CPU_PROCESS_FPS frames a second
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        continue
                    last_proc = now
                    t0 = time.monotonic()
                    tm = {}
                    frame_num += 1
                    processed += 1
                    if (processed - 1) % (interval + 1) == 0:
                        ta = time.monotonic()
                        dets = det.detect(frame)
                        tm["detect"] = time.monotonic() - ta
                        boxes = np.array([d[0] for d in dets], dtype=float).reshape(-1, 4)
                        scores = np.array([d[1] for d in dets], dtype=float)
                        classes = np.array([d[2] for d in dets], dtype=int)
                        ids = tracker.update(boxes, scores, classes, None) if tracker is not None else [0] * len(dets)
                        objs = []
                        for (b, sc, cl), tid in zip(dets, ids):
                            label = det.labels[cl] if cl < len(det.labels) else str(cl)
                            objs.append(ObjectResult(
                                gie_id=det.gie_id, class_id=cl, label=label, confidence=sc,
                                tracker_id=int(tid) if tid and tid > 0 else None,
                                left=float(b[0]), top=float(b[1]), width=float(b[2] - b[0]), height=float(b[3] - b[1])))
                    h, w = frame.shape[:2]
                    ta = time.monotonic()
                    self.emitter.process(cam, FrameResult(source_id=slot.index, frame_num=frame_num,
                                                          ntp_ns=time.time_ns(), src_width=w, src_height=h, objects=objs), w, h)
                    tm["emit"] = time.monotonic() - ta
                    ta = time.monotonic()
                    if publisher is not None:
                        publisher.send(self._draw(frame, objs))
                    tm["encode"] = time.monotonic() - ta
                    slot.stats.on_frame(time.monotonic(), (time.monotonic() - t0) * 1000.0)
                    if os.environ.get("CPU_DEBUG") and processed % 10 == 0:
                        log.info("timing %s: %s total=%.0fms", cam[-14:], {k: round(v * 1000) for k, v in tm.items()},
                                 (time.monotonic() - t0) * 1000)
                    slot.status, slot.reason = "RUNNING", None
            except Exception as e:
                log.exception("source loop failed", extra={"camera_id": cam})
                slot.status, slot.reason = "RECONNECTING", str(e)[:200]
                self.on_event("SOURCE_RECONNECTING", {"camera_id": cam, "reason": str(e)[:300]})
            finally:
                cap.release()
            if not slot.stop.is_set():
                self.on_event("SOURCE_RECONNECTING", {"camera_id": cam, "reason": slot.reason or "stream lost"})
                slot.stop.wait(2.0)
        if publisher is not None:
            publisher.close()

    # ------------------------------------------------------------- lifecycle
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {s.camera_id: {"status": s.status, "reason": s.reason, "fps": round(s.stats.fps(), 2),
                                  "input_fps": s.spec.get("fps"), "latency_ms": s.stats.latency_ms(),
                                  "frames": s.stats.frames, "deficit_frames": int(s.stats.deficit_frames)}
                    for s in self.slots.values()}

    def start(self, sources: list[dict[str, Any]]) -> None:
        for src in sources:
            self.add_source(src)

    def run(self) -> None:
        _LOOP.run()

    def stop(self) -> None:
        with self.lock:
            slots = list(self.slots.values())
        for s in slots:
            s.stop.set()
        for s in slots:
            if s.thread is not None:
                s.thread.join(timeout=5)
        for d in self.detectors:
            d.close()
        _LOOP.quit()
