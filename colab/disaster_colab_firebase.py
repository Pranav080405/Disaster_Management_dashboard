# --- 1. Mount Drive & Install Dependencies ---
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

!pip install -q ultralytics huggingface_hub fastapi uvicorn requests

import base64
import collections
import csv
import hmac
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import requests
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# --- 2. Config & Paths ---
input_dir = Path("/content/drive/MyDrive/kerala_flood_dataset")
video_path = input_dir / "kerala.mp4"
base_output_dir = Path("/content/drive/MyDrive/kerala_datatset_output_folder")
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = base_output_dir / f"run_{run_timestamp}"
run_dir.mkdir(parents=True, exist_ok=True)

assert video_path.exists(), f"Video file not found: {video_path}"

# Real-time drone simulation & local streaming settings
SIMULATE_REALTIME = True       # Pace video reading to wall-clock time as if recorded live
INFER_INTERVAL_S = 1.0         # Sample & run YOLO inference at 1 FPS
SERVER_HOST = "127.0.0.1"      # Local FastAPI bind address (exposed via Cloudflare Quick Tunnel)
SERVER_PORT = 8000             # Local FastAPI port
FRAME_BUFFER_MAXLEN = 60       # In-memory ring buffer capacity (never persisted to any cloud DB)
POST_COMPLETE_HOLD_S = 10.0    # Brief window after completion so clients fetch final frames & status

# --- 3. Cloudflare Workers KV & Stream Security Config ---
CF_ACCOUNT_ID = "YOUR_CLOUDFLARE_ACCOUNT_ID"
CF_NAMESPACE_ID = "YOUR_KV_NAMESPACE_ID"
CF_API_TOKEN = "YOUR_CLOUDFLARE_API_TOKEN"
API_SECRET = "YOUR_STRONG_API_SECRET"

for _cfg_name, _cfg_val in (
    ("CF_ACCOUNT_ID", CF_ACCOUNT_ID),
    ("CF_NAMESPACE_ID", CF_NAMESPACE_ID),
    ("CF_API_TOKEN", CF_API_TOKEN),
    ("API_SECRET", API_SECRET),
):
    assert _cfg_val and not _cfg_val.startswith("YOUR_"), (
        f"Please configure {_cfg_name} in Section 3 before running."
    )

CF_KV_KEY = "latest_tunnel_url"
CF_KV_ENDPOINT = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}"
    f"/storage/kv/namespaces/{CF_NAMESPACE_ID}/values/{CF_KV_KEY}"
)
CLOUDFLARED_LINUX_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TUNNEL_URL_PATTERN = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


# --- 4. In-Memory Ring Buffer & Protected FastAPI Server ---
class LiveFrameStore:
    """Thread-safe in-memory ring buffer for live annotated frames."""

    def __init__(self, run_name: str, maxlen: int = FRAME_BUFFER_MAXLEN):
        self._lock = threading.Lock()
        self._frames: collections.deque[dict] = collections.deque(maxlen=maxlen)
        self._run_name = run_name
        self._status = "running"
        self._latest_frame = 0
        self._processed = 0
        self._total_detections = 0
        self._total_input = 0

    def set_total_input(self, total_input: int):
        with self._lock:
            self._total_input = total_input

    def set_status(self, status: str, total_input: int | None = None):
        with self._lock:
            self._status = status
            if total_input is not None:
                self._total_input = total_input

    def push_frame(
        self,
        frame_num: int,
        frame_name: str,
        img_bgr,
        detections: int,
        max_conf: float,
        timestamp: str,
        metadata: dict | None = None,
    ):
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode {frame_name}")
        jpeg_bytes = len(buf)
        image_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        frame_meta = dict(metadata or {})
        frame_meta["jpeg_bytes"] = jpeg_bytes
        frame_meta["jpeg_quality"] = 75

        entry = {
            "frame": frame_num,
            "frame_name": frame_name,
            "detections": detections,
            "max_conf": round(max_conf, 4),
            "image_b64": image_b64,
            "timestamp": timestamp,
            "metadata": frame_meta,
        }
        with self._lock:
            self._frames.append(entry)
            self._latest_frame = frame_num
            self._processed = frame_num
            self._total_detections += detections

    def get_since(self, since: int) -> dict:
        with self._lock:
            new_frames = [item for item in self._frames if item["frame"] > since]
            return {
                "run_name": self._run_name,
                "status": self._status,
                "latest_frame": self._latest_frame,
                "processed": self._processed,
                "total_detections": self._total_detections,
                "total_input": self._total_input,
                "frames": new_frames,
            }


def create_fastapi_app(store: LiveFrameStore, api_secret: str) -> FastAPI:
    app = FastAPI(title="Disaster Edge Live Stream", docs_url=None, redoc_url=None)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/api/latest")
    def get_latest(
        since: int = Query(default=0, ge=0),
        authorization: str | None = Header(default=None),
    ):
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        token = authorization[len("Bearer "):].strip()
        if not hmac.compare_digest(token, api_secret):
            raise HTTPException(status_code=401, detail="Invalid API secret")
        return store.get_since(since)

    return app


def start_api_server(app: FastAPI, host: str, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.perf_counter() + 10.0
    health_url = f"http://{host}:{port}/health"
    while time.perf_counter() < deadline:
        try:
            resp = requests.get(health_url, timeout=0.5)
            if resp.ok:
                return server, thread
        except requests.RequestException:
            pass
        time.sleep(0.1)

    raise RuntimeError(f"FastAPI server failed to start on {host}:{port}")


# --- 5. Cloudflare Quick Tunnel & Workers KV Pointer Helpers ---
def ensure_cloudflared() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    target = Path("/usr/local/bin/cloudflared")
    print("[tunnel] Downloading cloudflared binary...", flush=True)
    resp = requests.get(CLOUDFLARED_LINUX_URL, stream=True, timeout=60)
    resp.raise_for_status()
    with open(target, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    target.chmod(0o755)
    return str(target)


def _drain_pipe(pipe):
    try:
        for _ in pipe:
            pass
    except Exception:
        pass


def start_cloudflared_tunnel(local_url: str, timeout_s: float = 30.0) -> tuple[subprocess.Popen, str]:
    binary = ensure_cloudflared()
    proc = subprocess.Popen(
        [binary, "tunnel", "--no-autoupdate", "--url", local_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    found_url = None
    recent_lines: list[str] = []
    deadline = time.perf_counter() + timeout_s
    assert proc.stdout is not None

    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            break
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.05)
            continue
        stripped = line.strip()
        if stripped:
            recent_lines.append(stripped)
            recent_lines = recent_lines[-20:]
        match = TUNNEL_URL_PATTERN.search(line)
        if match:
            found_url = match.group(0)
            break

    if not found_url:
        proc.terminate()
        raise RuntimeError(
            "Failed to parse trycloudflare.com URL from cloudflared output:\n"
            + "\n".join(recent_lines)
        )

    # Keep draining cloudflared output so the subprocess pipe never fills up
    threading.Thread(target=_drain_pipe, args=(proc.stdout,), daemon=True).start()
    return proc, found_url


def update_kv_tunnel_pointer(tunnel_url: str, status: str):
    """Publish only the ephemeral tunnel URL and status to Cloudflare Workers KV."""
    payload = {
        "tunnel_url": tunnel_url,
        "status": status,
        "updated_at": int(time.time()),
    }
    resp = requests.put(
        CF_KV_ENDPOINT,
        headers={
            "Authorization": f"Bearer {CF_API_TOKEN}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=15,
    )
    if not resp.ok:
        raise RuntimeError(f"Cloudflare KV PUT failed ({resp.status_code}): {resp.text}")


# --- 6. Live Drone Stream Simulator (No Pre-Extraction Buffer) ---
class LiveDroneStream:
    """Simulates a live drone camera feed: reads frames at real-time FPS without buffering ahead."""

    def __init__(self, source_path: Path, simulate_realtime: bool = True):
        self.cap = cv2.VideoCapture(str(source_path))
        assert self.cap.isOpened(), f"Failed to open video: {source_path}"
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration_s = self.total_frames / self.fps if self.fps > 0 else 0.0
        self.simulate_realtime = simulate_realtime

        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_pos_sec = 0.0
        self._latest_seq = 0
        self._ended = False
        self._ready = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)

    def start(self):
        self._thread.start()
        self._ready.wait(timeout=5.0)
        return self

    def _capture_loop(self):
        stream_start = time.perf_counter()
        frame_idx = 0
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                with self._lock:
                    self._ended = True
                self._ready.set()
                break

            pos_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            pos_sec = (pos_ms / 1000.0) if pos_ms > 0 else (frame_idx / self.fps)
            frame_idx += 1

            # Pace to wall-clock recording time so future frames aren't read ahead
            if self.simulate_realtime:
                target_wall = stream_start + pos_sec
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)

            with self._lock:
                # Overwrite with newest frame (drops stale frames if inference is busy)
                self._latest_frame = frame
                self._latest_pos_sec = pos_sec
                self._latest_seq += 1
            self._ready.set()

        self.cap.release()

    def grab_latest(self, last_seq: int):
        """Return (frame, pos_sec, seq, ended) for the newest available live frame."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == last_seq:
                return None, self._latest_pos_sec, last_seq, self._ended
            return self._latest_frame.copy(), self._latest_pos_sec, self._latest_seq, self._ended

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)


# --- 7. Load Model, Start Edge API + Quick Tunnel, Run Live Inference ---
weights_path = hf_hub_download(repo_id="dronefreak/visdrone-yolo11n", filename="best.pt")
model = YOLO(weights_path)

human_class_ids = [
    int(idx) for idx, name in model.names.items()
    if str(name).strip().lower() in {"pedestrian", "people", "person"}
]
device = 0 if torch.cuda.is_available() else "cpu"
print("Using device:", device, flush=True)

frame_store = LiveFrameStore(run_name=run_dir.name, maxlen=FRAME_BUFFER_MAXLEN)
fastapi_app = create_fastapi_app(frame_store, API_SECRET)
api_server = None
tunnel_proc = None
tunnel_url = ""
stream = None
completed_cleanly = False

csv_rows = []
latency_rows = []
saved_idx = 0
last_seq = -1

try:
    api_server, _ = start_api_server(fastapi_app, SERVER_HOST, SERVER_PORT)
    print(f"[api] FastAPI listening on http://{SERVER_HOST}:{SERVER_PORT}", flush=True)

    tunnel_proc, tunnel_url = start_cloudflared_tunnel(f"http://{SERVER_HOST}:{SERVER_PORT}")
    update_kv_tunnel_pointer(tunnel_url, status="running")
    print(f"[tunnel] Quick Tunnel active: {tunnel_url} (published to Cloudflare KV)", flush=True)

    stream = LiveDroneStream(video_path, simulate_realtime=SIMULATE_REALTIME).start()
    estimated_1fps = int(stream.duration_s / INFER_INTERVAL_S) + 1 if stream.duration_s > 0 else 0
    frame_store.set_total_input(estimated_1fps)

    print(
        f"[live] source={video_path.name} fps={stream.fps:.2f} duration={stream.duration_s:.1f}s "
        f"realtime={SIMULATE_REALTIME} infer_every={INFER_INTERVAL_S}s buffer_maxlen={FRAME_BUFFER_MAXLEN}",
        flush=True,
    )

    wall_start = time.perf_counter()
    next_tick_wall = wall_start

    while True:
        now = time.perf_counter()
        if now < next_tick_wall:
            time.sleep(min(0.05, next_tick_wall - now))
            continue

        frame, pos_sec, seq, ended = stream.grab_latest(last_seq)
        if frame is None:
            if ended:
                break
            time.sleep(0.02)
            continue

        last_seq = seq
        t_frame_start = time.perf_counter()
        saved_idx += 1
        frame_key = f"{saved_idx:04d}"
        out_name = f"frame_{frame_key}.jpg"
        out_path = run_dir / out_name

        # Advance next tick; if inference ran slower than INFER_INTERVAL_S, catch up cleanly
        while next_tick_wall <= t_frame_start:
            next_tick_wall += INFER_INTERVAL_S

        t0 = time.perf_counter()
        res = model.predict(
            source=frame,
            imgsz=1280,
            conf=0.20,
            iou=0.50,
            classes=human_class_ids if human_class_ids else None,
            device=device,
            save=False,
            verbose=False,
        )[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        img = frame
        boxes = res.boxes
        n_det = 0 if boxes is None else len(boxes)
        max_conf = 0.0

        if n_det > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            max_conf = float(confs.max())

            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)

                tag = "P"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.35
                thick = 1
                (tw, th), _ = cv2.getTextSize(tag, font, scale, thick)
                ty = y1 - 2 if y1 - th - 4 >= 0 else min(img.shape[0] - 2, y1 + th + 2)
                tx = max(0, min(x1, img.shape[1] - tw - 2))

                cv2.putText(img, tag, (tx, ty), font, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
                cv2.putText(img, tag, (tx, ty), font, scale, (0, 255, 0), thick, cv2.LINE_AA)

        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        draw_write_ms = (time.perf_counter() - t0) * 1000.0

        wall_elapsed = time.perf_counter() - wall_start
        height_px, width_px = img.shape[:2]
        channels = img.shape[2] if img.ndim == 3 else 1

        # Populate available image, inference, and GPS-ready telemetry metadata.
        # Future EXIF/XMP/MAVLink readers can set gps["available"]=True with lat/lon/alt/heading.
        frame_metadata = {
            "source_file": video_path.name,
            "source_fps": round(stream.fps, 2),
            "drone_sec": round(pos_sec, 2),
            "wall_sec": round(wall_elapsed, 2),
            "width": int(width_px),
            "height": int(height_px),
            "channels": int(channels),
            "resolution": f"{width_px}x{height_px}",
            "model": "dronefreak/visdrone-yolo11n",
            "imgsz": 1280,
            "conf_threshold": 0.20,
            "device": str(device),
            "infer_ms": round(infer_ms, 2),
            "gps": {
                "available": False,
                "latitude": None,
                "longitude": None,
                "altitude_m": None,
                "heading_deg": None,
                "source": "video_stream_no_exif",
            },
        }

        t0 = time.perf_counter()
        frame_store.push_frame(
            frame_num=saved_idx,
            frame_name=out_name,
            img_bgr=img,
            detections=n_det,
            max_conf=max_conf,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            metadata=frame_metadata,
        )
        buffer_ms = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_frame_start) * 1000.0

        csv_rows.append({
            "frame": out_name,
            "drone_sec": round(pos_sec, 2),
            "human_detections": n_det,
            "max_conf": round(max_conf, 4),
        })
        latency_rows.append({
            "frame": out_name,
            "drone_sec": round(pos_sec, 2),
            "wall_sec": round(wall_elapsed, 2),
            "infer_ms": round(infer_ms, 2),
            "draw_write_ms": round(draw_write_ms, 2),
            "buffer_ms": round(buffer_ms, 2),
            "total_ms": round(total_ms, 2),
            "detections": n_det,
        })

        print(
            f"[live] {out_name} (drone={pos_sec:.1f}s wall={wall_elapsed:.1f}s) | "
            f"infer={infer_ms:.1f}ms draw={draw_write_ms:.1f}ms "
            f"buffer={buffer_ms:.1f}ms total={total_ms:.1f}ms | det={n_det}",
            flush=True,
        )

    csv_path = run_dir / "detections_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "drone_sec", "human_detections", "max_conf"])
        writer.writeheader()
        writer.writerows(csv_rows)

    latency_csv_path = run_dir / "latency_log.csv"
    with open(latency_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame",
                "drone_sec",
                "wall_sec",
                "infer_ms",
                "draw_write_ms",
                "buffer_ms",
                "total_ms",
                "detections",
            ],
        )
        writer.writeheader()
        writer.writerows(latency_rows)

    frame_store.set_status("completed", total_input=len(csv_rows))
    update_kv_tunnel_pointer(tunnel_url, status="completed")
    completed_cleanly = True

    print(
        f"Finished! Buffered {len(csv_rows)} frames via {tunnel_url} + saved CSVs to {run_dir}. "
        f"Holding tunnel open for {POST_COMPLETE_HOLD_S:.0f}s for final client sync...",
        flush=True,
    )
    time.sleep(POST_COMPLETE_HOLD_S)
finally:
    if stream is not None:
        stream.stop()
    if not completed_cleanly and tunnel_url:
        try:
            update_kv_tunnel_pointer(tunnel_url, status="offline")
        except Exception as exc:
            print(f"[tunnel] Warning: failed to mark KV offline during shutdown: {exc}", flush=True)
    if tunnel_proc is not None and tunnel_proc.poll() is None:
        tunnel_proc.terminate()
        try:
            tunnel_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            tunnel_proc.kill()
    if api_server is not None:
        api_server.should_exit = True
    print("[shutdown] Edge API server and Cloudflare Quick Tunnel stopped cleanly.", flush=True)
