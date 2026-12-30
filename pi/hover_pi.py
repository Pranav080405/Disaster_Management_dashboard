from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import shutil
import signal
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query
from PIL import ExifTags, Image
from pyngrok import conf, ngrok

# --- Tunnel, Cloudflare KV & Security Config ---
# Set via environment variables on the Pi (recommended) or edit defaults below.
NGROK_AUTHTOKEN = os.environ.get("NGROK_AUTHTOKEN", "YOUR_NGROK_AUTHTOKEN")
NGROK_DOMAIN = os.environ.get("NGROK_DOMAIN", "")  # Optional static ngrok domain

CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID", "455e2c0f47fd8141768a075e226f0cc9")
CF_NAMESPACE_ID = os.environ.get("CF_NAMESPACE_ID", "c9778601aaa0482da2535d3ad2f0284d")
CF_API_TOKEN = os.environ.get("CF_API_TOKEN", "YOUR_CLOUDFLARE_API_TOKEN")
API_SECRET = os.environ.get("API_SECRET", "CHANGE_ME_STRONG_SECRET")

# --- Raspberry Pi Paths & Runtime Config ---
PI_BASE_DIR = Path("/home/pi4b/PiProjects/disaster_management")
WEIGHTS_DIR = PI_BASE_DIR / "weights"
OUTPUT_ROOT = PI_BASE_DIR / "output"

PORT = 8000
KEEP_SERVER_AFTER_DONE = True
SIMULATE_REALTIME = True
INFER_INTERVAL_S = 1.0
OUTPUT_SIZE: Tuple[int, int] = (640, 640)
JPEG_DISK_QUALITY = 88
JPEG_STREAM_QUALITY = 75
MAX_BATCH_FRAMES = 10  # Caps per-poll payload so Pi -> Android never hits 10s readTimeout
MEMORY_CACHE_MAX = 60

IST = timezone(timedelta(hours=5, minutes=30))
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".ts", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PRESETS: Dict[str, Dict[str, Any]] = {
    "cattle": {
        "input_path": Path("/home/pi4b/PiProjects/disaster_management/disaster_datasets/cattle_dataset.mp4"),
        "local_weights_path": WEIGHTS_DIR / "cattle_best.pt",
        "hf_repo": "nsagatov1/cattle-detection-yolov8",
        "hf_file": "best.pt",
        "target_classes": None,
        "label_tag": "C",
        "conf": 0.05,
        "iou": 0.50,
        "imgsz": 640,
        "box_thickness": 2,
        "label_scale": 0.55,
    },
    "people": {
        "input_path": Path("/home/pi4b/PiProjects/disaster_management/disaster_datasets/people_dataset.mp4"),
        "local_weights_path": WEIGHTS_DIR / "people_best.pt",
        "hf_repo": "dronefreak/visdrone-yolo11n",
        "hf_file": "best.pt",
        "target_classes": {"pedestrian", "people", "person"},
        "label_tag": "P",
        "conf": 0.20,
        "iou": 0.50,
        "imgsz": 640,
        "box_thickness": 1,
        "label_scale": 0.35,
    },
    "parrot": {
        "input_path": Path("/home/pi4b/PiProjects/crop_seg/Datasets/Parrot Sequioa_NRSC"),
        "local_weights_path": WEIGHTS_DIR / "people_best.pt",
        "hf_repo": "dronefreak/visdrone-yolo11n",
        "hf_file": "best.pt",
        "target_classes": {"pedestrian", "people", "person"},
        "label_tag": "P",
        "conf": 0.20,
        "iou": 0.50,
        "imgsz": 640,
        "box_thickness": 1,
        "label_scale": 0.35,
    },
}


def resolve_weights_path(local_weights_path: Path, hf_repo: str, hf_file: str) -> str:
    """Use local offline .pt weights when present; lazily download via Hugging Face only if missing."""
    if local_weights_path.is_file():
        print(f"[weights] Using offline local weights: {local_weights_path}", flush=True)
        return str(local_weights_path)

    print(f"[weights] Local weights not found at {local_weights_path}; downloading {hf_repo}/{hf_file}...", flush=True)
    from huggingface_hub import hf_hub_download

    downloaded = Path(hf_hub_download(repo_id=hf_repo, filename=hf_file))
    local_weights_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(str(downloaded), str(local_weights_path))
        print(f"[weights] Cached weights to {local_weights_path}", flush=True)
        return str(local_weights_path)
    except Exception as exc:
        print(f"[weights] Warning: could not copy weights to {local_weights_path}: {exc}", flush=True)
        return str(downloaded)


def discover_input_source(
    input_path: Path,
    preferred_video_name: str = "",
) -> Tuple[str, Union[Path, List[Path]]]:
    """Return ('video', video_path) or ('images', rgb_image_paths). Ignores .TIF/.dat files."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            return "video", input_path
        if suffix in IMAGE_EXTENSIONS:
            return "images", [input_path]
        raise ValueError(f"Unsupported input file type: {input_path}")

    files = sorted(
        (p for p in input_path.iterdir() if p.is_file()),
        key=lambda p: p.name.lower(),
    )

    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTENSIONS]
    if videos:
        if preferred_video_name.strip():
            preferred = [p for p in videos if p.name.lower() == preferred_video_name.strip().lower()]
            if preferred:
                return "video", preferred[0]
        return "video", videos[0]

    # No video found -> RGB images only (strictly ignores .TIF, .dat, and subdirectories).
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

    raise FileNotFoundError(f"No video or RGB images found in: {input_path}")


def _ratio_to_float(val: Any) -> Optional[float]:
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


def _parse_dms(dms: Any, ref: Any) -> Optional[float]:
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


def extract_gps_metadata(img_path: Path) -> Dict[str, Optional[float]]:
    """Extract lat, lon, alt from image EXIF GPS tags when available; otherwise None."""
    meta: Dict[str, Optional[float]] = {"lat": None, "lon": None, "alt": None}
    try:
        with Image.open(img_path) as im:
            gps_info: Dict[Any, Any] = {}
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


def resize_with_letterbox(
    frame: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, float, int, int]:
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


# --- Disk-Backed Frame Store & FastAPI Server ---
class RunFrameStore:
    """Serves frames from memory + the latest IST output folder on disk (never drops >60 frames)."""

    def __init__(self, run_dir: Optional[Path] = None, memory_maxlen: int = MEMORY_CACHE_MAX):
        self._lock = threading.Lock()
        self.run_dir = run_dir
        self._mem_cache: Deque[Dict[str, Any]] = deque(maxlen=memory_maxlen)
        self._disk_index: Dict[int, Dict[str, Any]] = {}
        self.run_state: Dict[str, Any] = {
            "run_name": run_dir.name if run_dir else "",
            "status": "starting",
            "latest_frame": 0,
            "processed": 0,
            "total_detections": 0,
        }
        if run_dir is not None:
            self.load_existing_from_disk(run_dir)

    def set_run_dir(self, run_dir: Path, status: str = "starting") -> None:
        with self._lock:
            self.run_dir = run_dir
            self._mem_cache.clear()
            self._disk_index.clear()
            self.run_state.update({
                "run_name": run_dir.name,
                "status": status,
                "latest_frame": 0,
                "processed": 0,
                "total_detections": 0,
            })

    def set_status(self, status: str) -> None:
        with self._lock:
            self.run_state["status"] = status

    def append_frame(self, meta: Dict[str, Any], image_b64: str) -> None:
        frame_num = int(meta["frame"])
        payload = dict(meta)
        payload["image_b64"] = image_b64

        with self._lock:
            self._mem_cache.append(payload)
            self._disk_index[frame_num] = dict(meta)
            self.run_state["latest_frame"] = max(int(self.run_state["latest_frame"]), frame_num)
            self.run_state["processed"] += 1
            self.run_state["total_detections"] += int(meta.get("detections", 0))

            if self.run_dir is not None:
                meta_path = self.run_dir / "frames_meta.jsonl"
                with open(meta_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(meta) + "\n")

    def load_existing_from_disk(self, run_dir: Path) -> int:
        """Load frames already saved in an output folder (supports --serve-latest replay)."""
        loaded_meta: Dict[str, Dict[str, Any]] = {}
        meta_path = run_dir / "frames_meta.jsonl"
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as mf:
                for line in mf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        loaded_meta[str(rec["frame_name"])] = rec
                    except Exception:
                        continue

        jpgs = sorted(
            (p for p in run_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}),
            key=lambda p: p.name.lower(),
        )
        total_det = 0
        with self._lock:
            self.run_dir = run_dir
            self._mem_cache.clear()
            self._disk_index.clear()
            for idx, jpg_path in enumerate(jpgs, start=1):
                rec = loaded_meta.get(jpg_path.name, {})
                det = int(rec.get("detections", 0))
                total_det += det
                entry = {
                    "frame": int(rec.get("frame", idx)),
                    "frame_name": jpg_path.name,
                    "detections": det,
                    "max_conf": float(rec.get("max_conf", 0.0)),
                    "lat": rec.get("lat"),
                    "lon": rec.get("lon"),
                    "alt": rec.get("alt"),
                    "timestamp": rec.get("timestamp", ""),
                }
                self._disk_index[entry["frame"]] = entry

            latest = max(self._disk_index.keys(), default=0)
            self.run_state.update({
                "run_name": run_dir.name,
                "status": "completed",
                "latest_frame": latest,
                "processed": len(self._disk_index),
                "total_detections": total_det,
            })
        return len(jpgs)

    def _read_frame_from_disk(self, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.run_dir is None:
            return None
        img_path = self.run_dir / str(meta["frame_name"])
        if not img_path.is_file():
            return None
        try:
            raw = img_path.read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
        except Exception:
            return None
        out = dict(meta)
        out["image_b64"] = b64
        return out

    def get_latest(self, since: int, limit: int = MAX_BATCH_FRAMES) -> Dict[str, Any]:
        with self._lock:
            mem_by_num = {int(item["frame"]): item for item in self._mem_cache if int(item["frame"]) > since}
            candidate_nums = sorted(num for num in self._disk_index if num > since)[:limit]
            state_snapshot = dict(self.run_state)
            pending_meta = [dict(self._disk_index[num]) for num in candidate_nums if num not in mem_by_num]

        frames: List[Dict[str, Any]] = []
        for num in candidate_nums:
            if num in mem_by_num:
                frames.append(mem_by_num[num])
            else:
                meta = next((m for m in pending_meta if int(m["frame"]) == num), None)
                if meta is not None:
                    loaded = self._read_frame_from_disk(meta)
                    if loaded is not None:
                        frames.append(loaded)

        return {
            "run_name": state_snapshot["run_name"],
            "status": state_snapshot["status"],
            "latest_frame": state_snapshot["latest_frame"],
            "processed": state_snapshot["processed"],
            "total_detections": state_snapshot["total_detections"],
            "frames": frames,
        }


def find_latest_output_run_dir(output_root: Path) -> Optional[Path]:
    if not output_root.exists():
        return None
    dirs = sorted(
        (p for p in output_root.iterdir() if p.is_dir()),
        key=lambda p: p.name,
    )
    return dirs[-1] if dirs else None


frame_store = RunFrameStore()
api_app = FastAPI(
    title="HOVER",
    description="Help Operations via Video Edge Real-time analytics",
)


@api_app.get("/api/latest")
def get_latest_frames(
    since: int = Query(default=0, ge=0),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    expected = f"Bearer {API_SECRET}"
    if not API_SECRET or API_SECRET == "CHANGE_ME_STRONG_SECRET" or authorization != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return frame_store.get_latest(since=since)


class _BackgroundUvicornServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        pass


def start_api_server(port: int = PORT) -> _BackgroundUvicornServer:
    prev_srv = getattr(sys, "_dm_uvicorn", None)
    if prev_srv is not None:
        prev_srv.should_exit = True
        time.sleep(0.3)

    config = uvicorn.Config(api_app, host="127.0.0.1", port=port, log_level="warning")
    server = _BackgroundUvicornServer(config)
    sys._dm_uvicorn = server
    threading.Thread(target=server.run, daemon=True).start()

    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                print(f"[api] FastAPI server listening on 127.0.0.1:{port}", flush=True)
                return server
        except OSError:
            time.sleep(0.2)

    raise RuntimeError(f"FastAPI server failed to bind on 127.0.0.1:{port}")


def _stop_previous_tunnel() -> None:
    # Avoid ngrok.get_tunnels() here: if no agent is running, pyngrok spawns an
    # unauthenticated ngrok process just to query it, triggering ERR_NGROK_4018.
    try:
        ngrok.kill()
    except Exception:
        pass
    time.sleep(0.4)


def start_ngrok_tunnel(run_dir: Optional[Path], port: int = PORT) -> str:
    if not NGROK_AUTHTOKEN or NGROK_AUTHTOKEN == "YOUR_NGROK_AUTHTOKEN":
        raise RuntimeError(
            "NGROK_AUTHTOKEN is not set. Export NGROK_AUTHTOKEN or set it in pi/hover_pi.py."
        )

    token = NGROK_AUTHTOKEN.strip()
    conf.get_default().auth_token = token
    ngrok.set_auth_token(token)
    _stop_previous_tunnel()

    kwargs: Dict[str, Any] = {"addr": port, "proto": "http"}
    if NGROK_DOMAIN.strip():
        kwargs["domain"] = NGROK_DOMAIN.strip()

    tunnel = ngrok.connect(**kwargs)
    url = tunnel.public_url.rstrip("/")
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]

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

    if run_dir is not None:
        (run_dir / "tunnel_url.txt").write_text(url + "\n", encoding="utf-8")
    return url


def publish_tunnel_to_kv(tunnel_url: str, status: str) -> None:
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


# --- Efficient Pi-Friendly Video & RGB Image Readers ---
class LiveVideoStream:
    """Reads video at sample cadence using grab() to skip intermediate decode work on Pi CPU."""

    def __init__(self, source_path: Path, interval_s: float = 1.0, simulate_realtime: bool = True):
        self.cap = cv2.VideoCapture(str(source_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {source_path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration_s = self.total_frames / self.fps if self.fps > 0 else 0.0
        self.interval_s = max(0.05, float(interval_s))
        self.simulate_realtime = simulate_realtime
        self._frame_idx = 0
        self._next_target_sec = 0.0
        self._seq = 0
        self._wall_start = time.perf_counter()

    def start(self) -> "LiveVideoStream":
        self._wall_start = time.perf_counter()
        return self

    def next_sample(self) -> Tuple[Optional[np.ndarray], float, int, bool, Dict[str, Optional[float]], float, float]:
        """Return (frame, pos_sec, seq, ended, gps_meta, skip_ms, read_ms)."""
        t_skip_start = time.perf_counter()
        skip_ms = 0.0

        while True:
            ok = self.cap.grab()
            if not ok:
                skip_ms = (time.perf_counter() - t_skip_start) * 1000.0
                return None, self._next_target_sec, self._seq, True, {"lat": None, "lon": None, "alt": None}, skip_ms, 0.0

            pos_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            pos_sec = (pos_ms / 1000.0) if pos_ms > 0 else (self._frame_idx / self.fps)
            self._frame_idx += 1

            if pos_sec + 1e-6 < self._next_target_sec:
                continue

            skip_ms = (time.perf_counter() - t_skip_start) * 1000.0
            if self.simulate_realtime:
                target_wall = self._wall_start + pos_sec
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)

            t_read_start = time.perf_counter()
            ok_ret, frame = self.cap.retrieve()
            read_ms = (time.perf_counter() - t_read_start) * 1000.0
            if not ok_ret or frame is None:
                continue

            self._seq += 1
            while self._next_target_sec <= pos_sec + 1e-6:
                self._next_target_sec += self.interval_s

            return frame, pos_sec, self._seq, False, {"lat": None, "lon": None, "alt": None}, skip_ms, read_ms

    def stop(self) -> None:
        self.cap.release()


class LiveImageStream:
    """Streams RGB images sequentially without video-to-frame extraction."""

    def __init__(self, image_paths: List[Path], interval_s: float = 1.0, simulate_realtime: bool = True):
        self.image_paths = image_paths
        self.interval_s = max(0.05, float(interval_s))
        self.simulate_realtime = simulate_realtime
        self.total_frames = len(image_paths)
        self._index = 0
        self._wall_start = time.perf_counter()

    def start(self) -> "LiveImageStream":
        self._wall_start = time.perf_counter()
        return self

    def next_sample(self) -> Tuple[Optional[np.ndarray], float, int, bool, Dict[str, Optional[float]], float, float]:
        """Return (frame, pos_sec, seq, ended, gps_meta, meta_ms, read_ms)."""
        while self._index < len(self.image_paths):
            img_path = self.image_paths[self._index]
            pos_sec = self._index * self.interval_s
            seq = self._index + 1
            self._index += 1

            if self.simulate_realtime and seq > 1:
                target_wall = self._wall_start + pos_sec
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)

            t_meta = time.perf_counter()
            gps_meta = extract_gps_metadata(img_path)
            meta_ms = (time.perf_counter() - t_meta) * 1000.0

            t_read = time.perf_counter()
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            read_ms = (time.perf_counter() - t_read) * 1000.0
            if frame is None:
                print(f"[warn] Skipping unreadable RGB image: {img_path.name}", flush=True)
                continue

            return frame, pos_sec, seq, False, gps_meta, meta_ms, read_ms

        return None, (self._index * self.interval_s), self._index, True, {"lat": None, "lon": None, "alt": None}, 0.0, 0.0

    def stop(self) -> None:
        pass


# --- Latency Summary Statistics ---
def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def format_latency_report(
    startup_ms: Dict[str, float],
    latency_rows: List[Dict[str, Any]],
    total_wall_s: float,
    mode: str,
    run_dir: Path,
) -> str:
    lines: List[str] = [
        "=" * 84,
        f"HOVER Raspberry Pi Latency Summary | run={run_dir.name} | mode={mode}",
        "=" * 84,
        "Startup Stages (ms):",
    ]
    for stage, val in startup_ms.items():
        lines.append(f"  {stage:<24} {val:>10.2f} ms")

    n = len(latency_rows)
    lines.append("")
    lines.append(f"Processed frames/images: {n} | Wall time: {total_wall_s:.2f} s | Throughput: {(n / total_wall_s) if total_wall_s > 0 else 0.0:.3f} fps")
    if n == 0:
        lines.append("No per-frame latency rows recorded.")
        lines.append("=" * 84)
        return "\n".join(lines)

    stage_col = "skip_ms" if "skip_ms" in latency_rows[0] else "meta_ms"
    metrics = [stage_col, "read_ms", "infer_ms", "draw_ms", "write_ms", "encode_ms", "total_ms", "wall_ms"]
    total_sum = sum(float(r["total_ms"]) for r in latency_rows) or 1.0

    lines.append("")
    lines.append(
        f"{'Metric':<12} {'Min':>9} {'Avg':>9} {'P50':>9} {'P95':>9} {'Max':>9} {'Sum(ms)':>11} {'Share%':>8}"
    )
    lines.append("-" * 84)
    for m in metrics:
        vals = sorted(float(r[m]) for r in latency_rows)
        s = sum(vals)
        share = (s / total_sum * 100.0) if m not in {"total_ms", "wall_ms"} else 100.0
        lines.append(
            f"{m:<12} {vals[0]:>9.2f} {s / n:>9.2f} {_percentile(vals, 50):>9.2f} "
            f"{_percentile(vals, 95):>9.2f} {vals[-1]:>9.2f} {s:>11.2f} {share:>7.1f}%"
        )
    lines.append("=" * 84)
    return "\n".join(lines)


def build_arg_parser(default_preset: str = "cattle") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HOVER Raspberry Pi Edge Analytics Pipeline")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default=default_preset)
    parser.add_argument("--input", type=str, default="", help="Override input video or RGB image directory")
    parser.add_argument("--weights", type=str, default="", help="Override local .pt weights path")
    parser.add_argument("--tag", type=str, default="", help="Override bounding-box label tag (e.g. C or P)")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--iou", type=float, default=None, help="Override IoU threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="Override YOLO imgsz (try 640 on Pi for speed)")
    parser.add_argument("--interval", type=float, default=INFER_INTERVAL_S, help="Inference interval in seconds")
    parser.add_argument("--output-root", type=str, default=str(OUTPUT_ROOT), help="Root output directory")
    parser.add_argument("--port", type=int, default=PORT, help="Local FastAPI port")
    parser.add_argument("--no-realtime", action="store_true", help="Process as fast as possible without waiting")
    parser.add_argument("--exit-when-done", action="store_true", help="Shut down tunnel/server immediately after run")
    parser.add_argument(
        "--serve-latest",
        action="store_true",
        help="Do not run inference; serve images from the latest IST subfolder in output-root",
    )
    return parser


def run_pipeline(args: argparse.Namespace) -> None:
    preset = dict(PRESETS[args.preset])
    input_path = Path(args.input) if args.input.strip() else Path(preset["input_path"])
    local_weights = Path(args.weights) if args.weights.strip() else Path(preset["local_weights_path"])
    label_tag = args.tag.strip() or str(preset["label_tag"])
    conf_thresh = preset["conf"] if args.conf is None else float(args.conf)
    iou_thresh = preset["iou"] if args.iou is None else float(args.iou)
    imgsz = preset["imgsz"] if args.imgsz is None else int(args.imgsz)
    box_thickness = int(preset["box_thickness"])
    label_scale = float(preset["label_scale"])
    target_classes: Optional[Set[str]] = preset["target_classes"]
    simulate_realtime = (not args.no_realtime) and SIMULATE_REALTIME
    output_root = Path(args.output_root)

    shutdown_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"\n[signal] Received signal {signum}; shutting down cleanly...", flush=True)
        shutdown_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    startup_ms: Dict[str, float] = {}

    if args.serve_latest:
        latest_dir = find_latest_output_run_dir(output_root)
        if latest_dir is None:
            raise FileNotFoundError(f"No output run folders found in: {output_root}")
        count = frame_store.load_existing_from_disk(latest_dir)
        print(f"[serve-latest] Loaded {count} frames from {latest_dir}", flush=True)
        run_dir = latest_dir
    else:
        run_timestamp = datetime.now(IST).strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = output_root / run_timestamp
        run_dir.mkdir(parents=True, exist_ok=True)
        frame_store.set_run_dir(run_dir, status="starting")

    t0 = time.perf_counter()
    start_api_server(port=args.port)
    startup_ms["api_server_start"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    tunnel_url = start_ngrok_tunnel(run_dir=run_dir, port=args.port)
    startup_ms["ngrok_tunnel_start"] = (time.perf_counter() - t0) * 1000.0
    print(f"\n{'=' * 78}\nEDGE TUNNEL URL (ngrok)\n  {tunnel_url}\n{'=' * 78}\n", flush=True)

    t0 = time.perf_counter()
    publish_tunnel_to_kv(tunnel_url, status="completed" if args.serve_latest else "running")
    startup_ms["kv_publish"] = (time.perf_counter() - t0) * 1000.0

    try:
        if args.serve_latest:
            print(f"[serve-latest] Serving {run_dir}; press Ctrl+C to stop.", flush=True)
            while not shutdown_event.is_set():
                time.sleep(0.5)
            return

        frame_store.set_status("running_inference")

        import torch
        from ultralytics import YOLO

        t0 = time.perf_counter()
        weights_path = resolve_weights_path(local_weights, str(preset["hf_repo"]), str(preset["hf_file"]))
        startup_ms["model_weights_resolve"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        model = YOLO(weights_path)
        startup_ms["model_yolo_load"] = (time.perf_counter() - t0) * 1000.0

        if target_classes:
            allowed = {c.strip().lower() for c in target_classes}
            target_class_ids: Optional[List[int]] = [
                int(idx) for idx, name in model.names.items()
                if str(name).strip().lower() in allowed
            ]
        else:
            target_class_ids = None

        device: Union[int, str] = 0 if torch.cuda.is_available() else "cpu"
        if device == "cpu" and imgsz > 640:
            print(
                f"[pi] Running on CPU with imgsz={imgsz}. Pass --imgsz 640 for faster Pi 4B throughput.",
                flush=True,
            )

        t0 = time.perf_counter()
        source_kind, source_target = discover_input_source(input_path)
        if source_kind == "video":
            assert isinstance(source_target, Path)
            stream: Union[LiveVideoStream, LiveImageStream] = LiveVideoStream(
                source_target,
                interval_s=args.interval,
                simulate_realtime=simulate_realtime,
            ).start()
            startup_ms["video_capture_open"] = (time.perf_counter() - t0) * 1000.0
            print(
                f"[live] preset={args.preset} mode=video source={source_target.name} "
                f"fps={stream.fps:.2f} duration={stream.duration_s:.1f}s imgsz={imgsz} "
                f"output={OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}",
                flush=True,
            )
        else:
            assert isinstance(source_target, list)
            stream = LiveImageStream(
                source_target,
                interval_s=args.interval,
                simulate_realtime=simulate_realtime,
            ).start()
            startup_ms["dataset_rgb_scan"] = (time.perf_counter() - t0) * 1000.0
            print(
                f"[live] preset={args.preset} mode=images folder={input_path} "
                f"count={stream.total_frames} imgsz={imgsz} output={OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}",
                flush=True,
            )

        csv_rows: List[Dict[str, Any]] = []
        latency_rows: List[Dict[str, Any]] = []
        saved_idx = 0
        wall_start = time.perf_counter()
        stage_key = "skip_ms" if source_kind == "video" else "meta_ms"

        try:
            while not shutdown_event.is_set():
                frame, pos_sec, seq, ended, gps_meta, stage_ms, read_ms = stream.next_sample()
                if frame is None:
                    if ended:
                        break
                    continue

                t_frame_start = time.perf_counter()
                saved_idx += 1
                out_name = f"frame_{saved_idx:04d}.jpg"
                out_path = run_dir / out_name

                t0 = time.perf_counter()
                pre_resize = imgsz <= max(OUTPUT_SIZE)
                if pre_resize:
                    img, _, _, _ = resize_with_letterbox(frame, OUTPUT_SIZE)
                    infer_source = img
                    scale_xy, pad_x, pad_y = 1.0, 0, 0
                else:
                    infer_source = frame
                pre_resize_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                res = model.predict(
                    source=infer_source,
                    imgsz=imgsz,
                    conf=conf_thresh,
                    iou=iou_thresh,
                    classes=target_class_ids if target_class_ids else None,
                    device=device,
                    save=False,
                    verbose=False,
                )[0]
                infer_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                if not pre_resize:
                    img, scale_xy, pad_x, pad_y = resize_with_letterbox(frame, OUTPUT_SIZE)
                out_w, out_h = OUTPUT_SIZE
                boxes = res.boxes
                n_det = 0 if boxes is None else len(boxes)
                max_conf = 0.0

                if n_det > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    max_conf = float(confs.max())

                    for (x1, y1, x2, y2), _c in zip(xyxy, confs):
                        rx1 = max(0, min(out_w - 1, int(round(x1 * scale_xy + pad_x))))
                        ry1 = max(0, min(out_h - 1, int(round(y1 * scale_xy + pad_y))))
                        rx2 = max(0, min(out_w - 1, int(round(x2 * scale_xy + pad_x))))
                        ry2 = max(0, min(out_h - 1, int(round(y2 * scale_xy + pad_y))))
                        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 255, 0), box_thickness)

                        font = cv2.FONT_HERSHEY_SIMPLEX
                        (tw, th), _ = cv2.getTextSize(label_tag, font, label_scale, 1)
                        ty = ry1 - 2 if ry1 - th - 4 >= 0 else min(out_h - 2, ry1 + th + 2)
                        tx = max(0, min(rx1, out_w - tw - 2))
                        cv2.putText(img, label_tag, (tx, ty), font, label_scale, (0, 0, 0), 2, cv2.LINE_AA)
                        cv2.putText(img, label_tag, (tx, ty), font, label_scale, (0, 255, 0), 1, cv2.LINE_AA)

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
                draw_ms = pre_resize_ms + (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_DISK_QUALITY])
                write_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                ok_jpg, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_STREAM_QUALITY])
                if not ok_jpg:
                    raise RuntimeError(f"Failed to JPEG-encode {out_name}")
                image_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                encode_ms = (time.perf_counter() - t0) * 1000.0

                meta_record = {
                    "frame": saved_idx,
                    "frame_name": out_name,
                    "detections": n_det,
                    "max_conf": round(max_conf, 4),
                    "lat": gps_meta.get("lat"),
                    "lon": gps_meta.get("lon"),
                    "alt": gps_meta.get("alt"),
                    "timestamp": datetime.now(IST).isoformat(timespec="seconds"),
                }
                frame_store.append_frame(meta_record, image_b64)

                total_ms = stage_ms + read_ms + infer_ms + draw_ms + write_ms + encode_ms
                wall_ms = (time.perf_counter() - wall_start) * 1000.0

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
                    stage_key: round(stage_ms, 2),
                    "read_ms": round(read_ms, 2),
                    "infer_ms": round(infer_ms, 2),
                    "draw_ms": round(draw_ms, 2),
                    "write_ms": round(write_ms, 2),
                    "encode_ms": round(encode_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "wall_ms": round(wall_ms, 2),
                    "detections": n_det,
                })

                print(
                    f"[live] {out_name} (drone={pos_sec:.1f}s wall={wall_ms / 1000.0:.1f}s) | "
                    f"{stage_key}={stage_ms:.1f}ms read={read_ms:.1f}ms infer={infer_ms:.1f}ms "
                    f"draw={draw_ms:.1f}ms write={write_ms:.1f}ms encode={encode_ms:.1f}ms "
                    f"total={total_ms:.1f}ms | det={n_det}",
                    flush=True,
                )
        finally:
            stream.stop()

        total_wall_s = time.perf_counter() - wall_start
        with open(run_dir / "detections_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["frame", "drone_sec", "detections", "max_conf", "lat", "lon", "alt"],
            )
            writer.writeheader()
            writer.writerows(csv_rows)

        latency_dir = run_dir / "latency_logs"
        latency_dir.mkdir(parents=True, exist_ok=True)
        with open(latency_dir / "latency_log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "frame",
                    "drone_sec",
                    stage_key,
                    "read_ms",
                    "infer_ms",
                    "draw_ms",
                    "write_ms",
                    "encode_ms",
                    "total_ms",
                    "wall_ms",
                    "detections",
                ],
            )
            writer.writeheader()
            writer.writerows(latency_rows)

        report = format_latency_report(
            startup_ms=startup_ms,
            latency_rows=latency_rows,
            total_wall_s=total_wall_s,
            mode=source_kind,
            run_dir=run_dir,
        )
        (latency_dir / "latency_log.txt").write_text(report + "\n", encoding="utf-8")
        print("\n" + report, flush=True)

        frame_store.set_status("completed")
        publish_tunnel_to_kv(tunnel_url, status="completed")
        print(f"Finished! Saved {len(csv_rows)} frames + logs to {run_dir}", flush=True)

        if KEEP_SERVER_AFTER_DONE and not args.exit_when_done and not shutdown_event.is_set():
            print(f"Edge server + tunnel staying up; press Ctrl+C to shut down: {tunnel_url}", flush=True)
            while not shutdown_event.is_set():
                time.sleep(0.5)
    finally:
        publish_tunnel_to_kv("", status="offline")
        _stop_previous_tunnel()
        srv = getattr(sys, "_dm_uvicorn", None)
        if srv is not None:
            srv.should_exit = True


def main(default_preset: str = "cattle") -> None:
    args = build_arg_parser(default_preset=default_preset).parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
