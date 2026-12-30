# --- 1. Mount Drive & Install Dependencies ---
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

!pip install -q ultralytics huggingface_hub fastapi uvicorn requests pyngrok

import base64
import csv
import json
import math
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query
from huggingface_hub import hf_hub_download
from PIL import ExifTags, Image
from pyngrok import conf, ngrok
from ultralytics import YOLO

# --- 2. Tunnel, Cloudflare KV & Security Config ---
NGROK_AUTHTOKEN = "YOUR_NGROK_AUTHTOKEN"  # Free token from https://dashboard.ngrok.com/get-started/your-authtoken
NGROK_DOMAIN = ""                         # Optional: free static domain (e.g. "your-name.ngrok-free.app")

CF_ACCOUNT_ID = "455e2c0f47fd8141768a075e226f0cc9"
CF_NAMESPACE_ID = "c9778601aaa0482da2535d3ad2f0284d"
CF_API_TOKEN = "YOUR_CLOUDFLARE_API_TOKEN"
API_SECRET = "CHANGE_ME_STRONG_SECRET"

# --- 3. Paths, Model & Runtime Config (Modular: edit only here; Android APK stays frozen) ---
PORT = 8000
KEEP_SERVER_AFTER_DONE = True
SIMULATE_REALTIME = True     # Pace video/image feed to wall-clock time as if recorded live
INFER_INTERVAL_S = 1.0       # Sample & run YOLO inference at 1 FPS
OUTPUT_SIZE = (640, 640)     # Resize annotated images to 640x640 to conserve 1GB ngrok bandwidth

# Detector configuration (switch model/dataset here without changing the Android APK)
# Cattle detector weights: nsagatov1/cattle-detection-yolov8 (aerial/drone YOLOv8)
# Human detector preset: MODEL_HF_REPO = "dronefreak/visdrone-yolo11n", TARGET_CLASSES = {"pedestrian", "people", "person"}, LABEL_TAG = "P", CONF_THRESHOLD = 0.20
MODEL_WEIGHTS_PATH = ""                              # Optional local/Drive .pt path (overrides HF download)
MODEL_HF_REPO = "nsagatov1/cattle-detection-yolov8"
MODEL_HF_FILE = "best.pt"
TARGET_CLASSES = None                                # None = all classes in model; or set e.g. {"pedestrian", "people", "person"}
LABEL_TAG = "C"
CONF_THRESHOLD = 0.05
IOU_THRESHOLD = 0.50
IMG_SIZE = 1280
BOX_THICKNESS = 2
LABEL_SCALE = 0.55

IST = timezone(timedelta(hours=5, minutes=30))

input_dir = Path("/content/drive/MyDrive/kerala_flood_dataset")
PREFERRED_VIDEO_NAME = "cattle_dataset.mp4"          # Preferred video if present; falls back to first video or RGB images

old_output_dir = Path("/content/drive/MyDrive/kerala_datatset_output_folder")
base_output_dir = Path("/content/drive/MyDrive/disaster_dataset_output_folder")
if old_output_dir.exists() and not base_output_dir.exists():
    old_output_dir.rename(base_output_dir)
    print(f"Renamed output folder: {old_output_dir} -> {base_output_dir}", flush=True)

run_timestamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
run_dir = base_output_dir / f"run_{run_timestamp}"
run_dir.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".ts", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_input_source(
    folder: Path,
    preferred_video_name: str = PREFERRED_VIDEO_NAME,
) -> tuple[str, Path | list[Path]]:
    """Return ('video', video_path) if a video exists, else ('images', rgb_image_paths)."""
    assert folder.exists() and folder.is_dir(), f"Input directory not found: {folder}"
    files = sorted(
        (p for p in folder.iterdir() if p.is_file()),
        key=lambda p: p.name.lower(),
    )

    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTENSIONS]
    if videos:
        if preferred_video_name.strip():
            preferred = [p for p in videos if p.name.lower() == preferred_video_name.strip().lower()]
            if preferred:
                return "video", preferred[0]
        return "video", videos[0]

    # No video found: fall back to RGB images (skipping video-to-frame extraction).
    # Prefer *_RGB.* files (e.g. Parrot Sequoia *_RGB.JPG) so multispectral bands are ignored.
    rgb_tagged = [
        p for p in files
        if p.suffix.lower() in IMAGE_EXTENSIONS
        and ("_rgb" in p.stem.lower() or p.stem.lower().endswith("rgb"))
    ]
    if rgb_tagged:
        return "images", rgb_tagged

    standard_images = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
    if standard_images:
        return "images", standard_images

    raise FileNotFoundError(f"No video or RGB images found in: {folder}")


source_kind, source_target = discover_input_source(input_dir)
if source_kind == "video":
    print(f"[source] Found video: {source_target}", flush=True)
else:
    print(
        f"[source] No video found in {input_dir}; using {len(source_target)} RGB images directly",
        flush=True,
    )

# --- 4. In-Memory Ring Buffer & FastAPI Server (Zero Cloud Frame Storage) ---
frame_buffer: deque[dict] = deque(maxlen=60)
state_lock = threading.Lock()
run_state = {
    "run_name": run_dir.name,
    "status": "starting",
    "latest_frame": 0,
    "processed": 0,
    "total_detections": 0,
}

api_app = FastAPI(
    title="HOVER",
    description="Help Operations via Video Edge Real-time analytics",
)


@api_app.get("/api/latest")
def get_latest_frames(
    since: int = Query(default=0, ge=0),
    authorization: str | None = Header(default=None),
):
    expected = f"Bearer {API_SECRET}"
    if not API_SECRET or authorization != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")

    with state_lock:
        new_frames = [item for item in frame_buffer if item["frame"] > since]
        return {
            "run_name": run_state["run_name"],
            "status": run_state["status"],
            "latest_frame": run_state["latest_frame"],
            "processed": run_state["processed"],
            "total_detections": run_state["total_detections"],
            "frames": new_frames,
        }


class _BackgroundUvicornServer(uvicorn.Server):
    def install_signal_handlers(self):
        # Signal handlers can only be registered on the main thread
        pass


def start_api_server():
    prev_srv = getattr(sys, "_dm_uvicorn", None)
    if prev_srv is not None:
        prev_srv.should_exit = True
        time.sleep(0.5)

    config = uvicorn.Config(api_app, host="127.0.0.1", port=PORT, log_level="warning")
    server = _BackgroundUvicornServer(config)
    sys._dm_uvicorn = server
    threading.Thread(target=server.run, daemon=True).start()

    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=0.5):
                print(f"[api] FastAPI server listening on 127.0.0.1:{PORT}", flush=True)
                return
        except OSError:
            time.sleep(0.2)

    raise RuntimeError(f"FastAPI server failed to bind on 127.0.0.1:{PORT}")


# --- 5. ngrok Tunnel & Cloudflare Workers KV Discovery ---
def _stop_previous_tunnel():
    try:
        ngrok.kill()
    except Exception:
        pass
    time.sleep(0.5)


def start_ngrok_tunnel() -> str:
    if not NGROK_AUTHTOKEN or NGROK_AUTHTOKEN == "YOUR_NGROK_AUTHTOKEN":
        raise RuntimeError(
            "NGROK_AUTHTOKEN is not set. Get a free authtoken from "
            "https://dashboard.ngrok.com/get-started/your-authtoken"
        )

    token = NGROK_AUTHTOKEN.strip()
    conf.get_default().auth_token = token
    ngrok.set_auth_token(token)
    _stop_previous_tunnel()

    kwargs = {"addr": PORT, "proto": "http"}
    if NGROK_DOMAIN.strip():
        kwargs["domain"] = NGROK_DOMAIN.strip()

    tunnel = ngrok.connect(**kwargs)
    url = tunnel.public_url.rstrip("/")
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]

    # Verify the tunnel actually reaches FastAPI (expect HTTP 401 without Bearer token)
    for attempt in range(1, 6):
        try:
            resp = requests.get(
                f"{url}/api/latest?since=0",
                headers={"ngrok-skip-browser-warning": "true"},
                timeout=8,
            )
            if resp.status_code in (200, 401):
                print(
                    f"[tunnel] health check OK (FastAPI reachable, HTTP {resp.status_code}) -> {url}",
                    flush=True,
                )
                break
            print(f"[tunnel] health check -> HTTP {resp.status_code} ({url})", flush=True)
        except Exception as exc:
            print(f"[tunnel] health check attempt {attempt}/5 failed: {exc}", flush=True)
        time.sleep(1.5)
    else:
        raise RuntimeError(f"ngrok tunnel {url} did not respond on /api/latest")

    (run_dir / "tunnel_url.txt").write_text(url + "\n", encoding="utf-8")
    return url


def publish_tunnel_to_kv(tunnel_url: str, status: str):
    """Publish only the ephemeral tunnel URL and status to Cloudflare Workers KV."""
    if not CF_API_TOKEN or CF_API_TOKEN == "YOUR_CLOUDFLARE_API_TOKEN":
        print("[kv] skipped (CF_API_TOKEN not set)", flush=True)
        return

    kv_url = (
        f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}"
        f"/storage/kv/namespaces/{CF_NAMESPACE_ID}/values/latest_tunnel_url"
    )
    payload = {
        "tunnel_url": tunnel_url,
        "status": status,
        "updated_at": int(time.time()),
    }
    resp = requests.put(
        kv_url,
        headers={
            "Authorization": f"Bearer {CF_API_TOKEN}",
            "Content-Type": "application/json",
        },
        data=json.dumps(payload),
        timeout=15,
    )
    if not resp.ok:
        print(f"[kv] warning: HTTP {resp.status_code} {resp.text}", flush=True)
    else:
        print(f"[kv] published latest_tunnel_url ({status}): {tunnel_url}", flush=True)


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

            if self.simulate_realtime:
                target_wall = stream_start + pos_sec
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)

            with self._lock:
                self._latest_frame = frame
                self._latest_pos_sec = pos_sec
                self._latest_seq += 1
            self._ready.set()

        self.cap.release()

    def grab_latest(self, last_seq: int):
        """Return (frame, pos_sec, seq, ended, gps_meta) for the newest available live frame."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == last_seq:
                return None, self._latest_pos_sec, last_seq, self._ended, None
            return (
                self._latest_frame.copy(),
                self._latest_pos_sec,
                self._latest_seq,
                self._ended,
                {"lat": None, "lon": None, "alt": None},
            )

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)


def _ratio_to_float(val) -> float | None:
    if val is None:
        return None
    try:
        if isinstance(val, tuple) and len(val) == 2:
            num, den = float(val[0]), float(val[1])
            out = num / den if den != 0 else None
        else:
            out = float(val)
        return out if (out is not None and math.isfinite(out)) else None
    except Exception:
        return None


def _parse_dms(dms, ref) -> float | None:
    if not dms or len(dms) != 3:
        return None
    d = _ratio_to_float(dms[0])
    m = _ratio_to_float(dms[1])
    s = _ratio_to_float(dms[2])
    if d is None or m is None or s is None:
        return None
    deg = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", errors="ignore")
    if str(ref).strip().upper() in {"S", "W"}:
        deg = -deg
    return deg if math.isfinite(deg) else None


def extract_gps_metadata(img_path: Path) -> dict[str, float | None]:
    """Extract lat, lon, alt from image EXIF GPS tags when available; otherwise None."""
    meta: dict[str, float | None] = {"lat": None, "lon": None, "alt": None}
    try:
        with Image.open(img_path) as im:
            gps_info = {}
            exif = im.getexif()
            if exif:
                gps_ifd = exif.get_ifd(0x8825)
                if gps_ifd:
                    gps_info = dict(gps_ifd)
            if not gps_info and hasattr(im, "_getexif"):
                legacy = im._getexif() or {}
                for tag_id, val in legacy.items():
                    if ExifTags.TAGS.get(tag_id) == "GPSInfo" and isinstance(val, dict):
                        gps_info = val
                        break
            if not gps_info:
                return meta

            lat = _parse_dms(gps_info.get(2), gps_info.get(1, "N"))
            lon = _parse_dms(gps_info.get(4), gps_info.get(3, "E"))
            alt = _ratio_to_float(gps_info.get(6))
            if alt is not None:
                alt_ref = gps_info.get(5, 0)
                if isinstance(alt_ref, bytes):
                    alt_ref = int.from_bytes(alt_ref, "big")
                if alt_ref == 1:
                    alt = -alt
                alt = round(alt, 2)

            meta["lat"] = round(lat, 6) if lat is not None else None
            meta["lon"] = round(lon, 6) if lon is not None else None
            meta["alt"] = alt
    except Exception:
        pass
    return meta


class LiveImageStream:
    """Streams pre-extracted RGB images sequentially without video-to-frame extraction."""

    def __init__(self, image_paths: list[Path], interval_s: float = 1.0):
        self.image_paths = image_paths
        self.interval_s = interval_s
        self.total_frames = len(image_paths)
        self._index = 0

    def start(self):
        return self

    def grab_latest(self, last_seq: int):
        while self._index < len(self.image_paths):
            img_path = self.image_paths[self._index]
            seq = self._index + 1
            pos_sec = self._index * self.interval_s
            self._index += 1
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                print(f"[warn] Skipping unreadable RGB image: {img_path.name}", flush=True)
                continue
            gps_meta = extract_gps_metadata(img_path)
            return frame, pos_sec, seq, (self._index >= len(self.image_paths)), gps_meta
        return None, (self._index * self.interval_s), last_seq, True, None

    def stop(self):
        pass


def resize_with_letterbox(frame, target_size: tuple[int, int] = (640, 640)):
    """Resize frame to target_size (w, h) preserving aspect ratio with #010409 padding."""
    target_w, target_h = target_size
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), (9, 4, 1), dtype=resized.dtype)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


# --- 7. Start FastAPI + ngrok Tunnel + Publish URL to KV ---
start_api_server()
tunnel_url = start_ngrok_tunnel()
print(f"\n{'=' * 78}\nEDGE TUNNEL URL (ngrok)\n  {tunnel_url}\n{'=' * 78}\n", flush=True)
publish_tunnel_to_kv(tunnel_url, status="running")

with state_lock:
    run_state["status"] = "running_inference"

# --- 8. Load Model & Run Live Edge Inference ---
if MODEL_WEIGHTS_PATH.strip():
    weights_path = MODEL_WEIGHTS_PATH.strip()
else:
    weights_path = hf_hub_download(repo_id=MODEL_HF_REPO, filename=MODEL_HF_FILE)
model = YOLO(weights_path)

if TARGET_CLASSES:
    allowed_classes = {str(c).strip().lower() for c in TARGET_CLASSES}
    target_class_ids = [
        int(idx) for idx, name in model.names.items()
        if str(name).strip().lower() in allowed_classes
    ]
else:
    target_class_ids = None

device = 0 if torch.cuda.is_available() else "cpu"
print(f"Using device: {device} | model={MODEL_WEIGHTS_PATH.strip() or MODEL_HF_REPO} | tag={LABEL_TAG}", flush=True)

if source_kind == "video":
    stream = LiveDroneStream(source_target, simulate_realtime=SIMULATE_REALTIME).start()
    print(
        f"[live] mode=video source={source_target.name} fps={stream.fps:.2f} "
        f"duration={stream.duration_s:.1f}s realtime={SIMULATE_REALTIME} "
        f"infer_every={INFER_INTERVAL_S}s output_size={OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}",
        flush=True,
    )
else:
    stream = LiveImageStream(source_target, interval_s=INFER_INTERVAL_S).start()
    print(
        f"[live] mode=images folder={input_dir.name} count={stream.total_frames} "
        f"realtime={SIMULATE_REALTIME} infer_every={INFER_INTERVAL_S}s "
        f"output_size={OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}",
        flush=True,
    )

csv_rows = []
latency_rows = []
saved_idx = 0
total_detections = 0
last_seq = -1
wall_start = time.perf_counter()
next_tick_wall = wall_start

try:
    while True:
        if SIMULATE_REALTIME:
            now = time.perf_counter()
            if now < next_tick_wall:
                time.sleep(min(0.05, next_tick_wall - now))
                continue

        frame, pos_sec, seq, ended, gps_meta = stream.grab_latest(last_seq)
        if frame is None:
            if ended:
                break
            time.sleep(0.02)
            continue
        gps_meta = gps_meta or {"lat": None, "lon": None, "alt": None}

        last_seq = seq
        t_frame_start = time.perf_counter()
        saved_idx += 1
        out_name = f"frame_{saved_idx:04d}.jpg"
        out_path = run_dir / out_name

        while next_tick_wall <= t_frame_start:
            next_tick_wall += INFER_INTERVAL_S

        t0 = time.perf_counter()
        res = model.predict(
            source=frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=target_class_ids if target_class_ids else None,
            device=device,
            save=False,
            verbose=False,
        )[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        img, scale_xy, pad_x, pad_y = resize_with_letterbox(frame, OUTPUT_SIZE)
        out_w, out_h = OUTPUT_SIZE
        boxes = res.boxes
        n_det = 0 if boxes is None else len(boxes)
        max_conf = 0.0

        if n_det > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            max_conf = float(confs.max())

            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                rx1 = max(0, min(out_w - 1, int(round(x1 * scale_xy + pad_x))))
                ry1 = max(0, min(out_h - 1, int(round(y1 * scale_xy + pad_y))))
                rx2 = max(0, min(out_w - 1, int(round(x2 * scale_xy + pad_x))))
                ry2 = max(0, min(out_h - 1, int(round(y2 * scale_xy + pad_y))))
                cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 255, 0), BOX_THICKNESS)

                tag = LABEL_TAG
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = LABEL_SCALE
                thick = 1
                (tw, th), _ = cv2.getTextSize(tag, font, scale, thick)
                ty = ry1 - 2 if ry1 - th - 4 >= 0 else min(out_h - 2, ry1 + th + 2)
                tx = max(0, min(rx1, out_w - tw - 2))

                cv2.putText(img, tag, (tx, ty), font, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
                cv2.putText(img, tag, (tx, ty), font, scale, (0, 255, 0), thick, cv2.LINE_AA)

        # Draw detection count overlay directly on the frame
        overlay_text = f"Detections: {n_det}"
        ov_font = cv2.FONT_HERSHEY_SIMPLEX
        ov_scale = 0.7
        ov_thick = 2
        (ow, oh), _ = cv2.getTextSize(overlay_text, ov_font, ov_scale, ov_thick)
        cv2.rectangle(img, (10, 10), (22 + ow, 22 + oh), (13, 17, 23), -1)
        cv2.rectangle(img, (10, 10), (22 + ow, 22 + oh), (63, 185, 80) if n_det > 0 else (48, 54, 61), 1)
        cv2.putText(
            img,
            overlay_text,
            (16, 16 + oh),
            ov_font,
            ov_scale,
            (63, 185, 80) if n_det > 0 else (230, 237, 243),
            ov_thick,
            cv2.LINE_AA,
        )

        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        draw_write_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ok_jpg, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok_jpg:
            raise RuntimeError(f"Failed to JPEG-encode {out_name}")
        image_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        encode_ms = (time.perf_counter() - t0) * 1000.0

        total_detections += n_det
        with state_lock:
            frame_buffer.append({
                "frame": saved_idx,
                "frame_name": out_name,
                "detections": n_det,
                "max_conf": round(max_conf, 4),
                "lat": gps_meta.get("lat"),
                "lon": gps_meta.get("lon"),
                "alt": gps_meta.get("alt"),
                "image_b64": image_b64,
                "timestamp": datetime.now(IST).isoformat(timespec="seconds"),
            })
            run_state["latest_frame"] = saved_idx
            run_state["processed"] = saved_idx
            run_state["total_detections"] = total_detections

        total_ms = (time.perf_counter() - t_frame_start) * 1000.0
        wall_elapsed = time.perf_counter() - wall_start

        csv_rows.append({
            "frame": out_name,
            "drone_sec": round(pos_sec, 2),
            "detections": n_det,
            "max_conf": round(max_conf, 4),
            "lat": "" if gps_meta.get("lat") is None else gps_meta["lat"],
            "lon": "" if gps_meta.get("lon") is None else gps_meta["lon"],
            "alt": "" if gps_meta.get("alt") is None else gps_meta["alt"],
        })
        latency_rows.append({
            "frame": out_name,
            "drone_sec": round(pos_sec, 2),
            "wall_sec": round(wall_elapsed, 2),
            "infer_ms": round(infer_ms, 2),
            "draw_write_ms": round(draw_write_ms, 2),
            "encode_ms": round(encode_ms, 2),
            "total_ms": round(total_ms, 2),
            "detections": n_det,
        })

        print(
            f"[live] {out_name} (drone={pos_sec:.1f}s wall={wall_elapsed:.1f}s) | "
            f"infer={infer_ms:.1f}ms draw={draw_write_ms:.1f}ms "
            f"encode={encode_ms:.1f}ms total={total_ms:.1f}ms | det={n_det}",
            flush=True,
        )
finally:
    stream.stop()

csv_path = run_dir / "detections_summary.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["frame", "drone_sec", "detections", "max_conf", "lat", "lon", "alt"])
    writer.writeheader()
    writer.writerows(csv_rows)

latency_csv_path = run_dir / "latency_log.csv"
with open(latency_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["frame", "drone_sec", "wall_sec", "infer_ms", "draw_write_ms", "encode_ms", "total_ms", "detections"],
    )
    writer.writeheader()
    writer.writerows(latency_rows)

with state_lock:
    run_state["status"] = "completed"

publish_tunnel_to_kv(tunnel_url, status="completed")
print(f"Finished! Buffered {len(csv_rows)} live frames + saved CSVs to {run_dir}", flush=True)

if KEEP_SERVER_AFTER_DONE:
    print(f"Edge server + tunnel staying up; interrupt cell to shut down: {tunnel_url}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        publish_tunnel_to_kv("", status="offline")
        _stop_previous_tunnel()
        srv = getattr(sys, "_dm_uvicorn", None)
        if srv is not None:
            srv.should_exit = True
else:
    publish_tunnel_to_kv("", status="offline")
    _stop_previous_tunnel()
