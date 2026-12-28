# --- 1. Mount Drive & Install Dependencies ---
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

!pip install -q ultralytics huggingface_hub fastapi uvicorn requests

import base64
import csv
import json
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import requests
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# --- 2. Cloudflare KV & Security Config ---
CF_ACCOUNT_ID = "455e2c0f47fd8141768a075e226f0cc9"
CF_NAMESPACE_ID = "c9778601aaa0482da2535d3ad2f0284d"
CF_API_TOKEN = "YOUR_CLOUDFLARE_API_TOKEN"
API_SECRET = "CHANGE_ME_STRONG_SECRET"

# --- 3. Paths & Runtime Config ---
PORT = 8000
TUNNEL_WAIT_S = 90
KEEP_SERVER_AFTER_DONE = True
SIMULATE_REALTIME = True     # Pace video reading to wall-clock time as if recorded live
INFER_INTERVAL_S = 1.0       # Sample & run YOLO inference at 1 FPS

IST = timezone(timedelta(hours=5, minutes=30))

input_dir = Path("/content/drive/MyDrive/kerala_flood_dataset")
video_path = input_dir / "kerala.mp4"
base_output_dir = Path("/content/drive/MyDrive/kerala_datatset_output_folder")
run_timestamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
run_dir = base_output_dir / f"run_{run_timestamp}"
run_dir.mkdir(parents=True, exist_ok=True)

assert video_path.exists(), f"Video file not found: {video_path}"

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

api_app = FastAPI(title="Disaster Management Edge Stream")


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


# --- 5. Cloudflare Quick Tunnel & Workers KV Discovery ---
def _stop_previous_tunnel():
    prev_proc = getattr(sys, "_dm_tunnel", None)
    if prev_proc is not None:
        try:
            prev_proc.terminate()
            prev_proc.wait(timeout=3)
        except Exception:
            try:
                prev_proc.kill()
            except Exception:
                pass
        sys._dm_tunnel = None
    subprocess.run(["pkill", "-9", "-x", "cloudflared"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)


def start_quick_tunnel() -> str:
    exe = shutil.which("cloudflared")
    if exe is None:
        print("[tunnel] installing cloudflared...", flush=True)
        subprocess.run(
            "wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/"
            "cloudflared-linux-amd64.deb -O /tmp/cf.deb && dpkg -i /tmp/cf.deb >/dev/null 2>&1",
            shell=True,
            check=False,
        )
        exe = shutil.which("cloudflared")
        if exe is None:
            raise RuntimeError("cloudflared binary not available")

    _stop_previous_tunnel()
    log_path = run_dir / "tunnel.log"
    proc = subprocess.Popen(
        [exe, "tunnel", "--url", f"http://127.0.0.1:{PORT}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    sys._dm_tunnel = proc

    found = threading.Event()
    holder: dict[str, str] = {}

    def reader():
        with open(log_path, "a", encoding="utf-8", errors="replace") as log_fh:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fh.write(line)
                log_fh.flush()
                m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                if m and "url" not in holder:
                    holder["url"] = m.group(0)
                if "Registered tunnel connection" in line or "connection registered" in line.lower():
                    if "url" in holder:
                        found.set()

    threading.Thread(target=reader, daemon=True).start()
    found.wait(TUNNEL_WAIT_S)
    url = holder.get("url")
    if not url:
        raise RuntimeError(f"Failed to capture trycloudflare.com URL within {TUNNEL_WAIT_S}s")
    (run_dir / "tunnel_url.txt").write_text(url + "\n", encoding="utf-8")
    # Allow brief DNS propagation before publishing to Workers KV
    time.sleep(10)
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
        """Return (frame, pos_sec, seq, ended) for the newest available live frame."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == last_seq:
                return None, self._latest_pos_sec, last_seq, self._ended
            return self._latest_frame.copy(), self._latest_pos_sec, self._latest_seq, self._ended

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)


# --- 7. Start FastAPI + Quick Tunnel + Publish URL to KV ---
start_api_server()
tunnel_url = start_quick_tunnel()
print(f"\n{'=' * 78}\nEDGE TUNNEL URL\n  {tunnel_url}\n{'=' * 78}\n", flush=True)
publish_tunnel_to_kv(tunnel_url, status="running")

with state_lock:
    run_state["status"] = "running_inference"

# --- 8. Load Model & Run Live Edge Inference ---
weights_path = hf_hub_download(repo_id="dronefreak/visdrone-yolo11n", filename="best.pt")
model = YOLO(weights_path)

human_class_ids = [
    int(idx) for idx, name in model.names.items()
    if str(name).strip().lower() in {"pedestrian", "people", "person"}
]
device = 0 if torch.cuda.is_available() else "cpu"
print("Using device:", device, flush=True)

stream = LiveDroneStream(video_path, simulate_realtime=SIMULATE_REALTIME).start()
print(
    f"[live] source={video_path.name} fps={stream.fps:.2f} duration={stream.duration_s:.1f}s "
    f"realtime={SIMULATE_REALTIME} infer_every={INFER_INTERVAL_S}s",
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
        out_name = f"frame_{saved_idx:04d}.jpg"
        out_path = run_dir / out_name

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
            "human_detections": n_det,
            "max_conf": round(max_conf, 4),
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
    writer = csv.DictWriter(f, fieldnames=["frame", "drone_sec", "human_detections", "max_conf"])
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
