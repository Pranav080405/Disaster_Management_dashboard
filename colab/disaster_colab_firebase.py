# --- 1. Mount Drive & Install Dependencies ---
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

!pip install -q ultralytics huggingface_hub firebase-admin

import base64
import csv
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import firebase_admin
import torch
from firebase_admin import credentials, db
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

# Real-time drone simulation settings
SIMULATE_REALTIME = True     # Pace video reading to wall-clock time as if recorded live
INFER_INTERVAL_S = 1.0       # Sample & run YOLO inference at 1 FPS
TRANSMIT_INTERVAL_S = 3.0    # Transmit inferenced frame to Firebase every 3 seconds

# --- 3. Firebase Config (Free Spark Plan — Realtime Database Only) ---
FIREBASE_CRED_PATH = "/content/drive/MyDrive/firebase-key.json"
FIREBASE_DB_URL = "https://YOUR-PROJECT-ID-default-rtdb.firebaseio.com"

assert Path(FIREBASE_CRED_PATH).exists(), f"Firebase key not found: {FIREBASE_CRED_PATH}"

if not firebase_admin._apps:
    cred = credentials.Certificate(FIREBASE_CRED_PATH)
    firebase_admin.initialize_app(cred, {
        "databaseURL": FIREBASE_DB_URL.rstrip("/"),
    })

live_ref = db.reference("disaster_live")


def push_frames_batch_to_firebase(
    pending_frames: list[dict],
    run_name: str,
    processed: int,
    total_detections: int,
):
    """Encode a batch of annotated frames as Base64 JPEGs and push to Firebase RTDB."""
    if not pending_frames:
        return

    frames_patch = {}
    for item in pending_frames:
        ok, buf = cv2.imencode(".jpg", item["img_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode {item['frame_name']}")
        image_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        frames_patch[item["frame_key"]] = {
            "frame": item["frame_name"],
            "detections": item["n_det"],
            "max_conf": round(item["max_conf"], 4),
            "image_b64": image_b64,
            "timestamp": item["timestamp"],
        }

    last_item = pending_frames[-1]
    live_ref.child("frames").update(frames_patch)
    live_ref.update({
        "run_name": run_name,
        "status": "running_inference",
        "processed": processed,
        "total_detections": total_detections,
        "latest_frame": last_item["frame_name"],
        "latest_detections": last_item["n_det"],
        "latest_max_conf": round(last_item["max_conf"], 4),
    })


# --- 4. Live Drone Stream Simulator (No Pre-Extraction Buffer) ---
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


# --- 5. Load Model & Run Live Edge Inference ---
weights_path = hf_hub_download(repo_id="dronefreak/visdrone-yolo11n", filename="best.pt")
model = YOLO(weights_path)

human_class_ids = [
    int(idx) for idx, name in model.names.items()
    if str(name).strip().lower() in {"pedestrian", "people", "person"}
]
device = 0 if torch.cuda.is_available() else "cpu"
print("Using device:", device, flush=True)

stream = LiveDroneStream(video_path, simulate_realtime=SIMULATE_REALTIME).start()
estimated_1fps = int(stream.duration_s / INFER_INTERVAL_S) + 1 if stream.duration_s > 0 else 0

live_ref.set({
    "run_name": run_dir.name,
    "status": "running_inference",
    "total_input": estimated_1fps,
    "processed": 0,
    "total_detections": 0,
    "frames": {},
})

print(
    f"[live] source={video_path.name} fps={stream.fps:.2f} duration={stream.duration_s:.1f}s "
    f"realtime={SIMULATE_REALTIME} infer_every={INFER_INTERVAL_S}s transmit_every={TRANSMIT_INTERVAL_S}s",
    flush=True,
)

csv_rows = []
latency_rows = []
pending_tx = []
saved_idx = 0
total_detections = 0
last_seq = -1
wall_start = time.perf_counter()
next_tick_wall = wall_start
last_transmit_wall = wall_start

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

        total_detections += n_det
        pending_tx.append({
            "img_bgr": img.copy(),
            "frame_key": frame_key,
            "frame_name": out_name,
            "n_det": n_det,
            "max_conf": max_conf,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })

        now_tx = time.perf_counter()
        should_transmit = (now_tx - last_transmit_wall) >= TRANSMIT_INTERVAL_S
        firebase_ms = 0.0
        tx_count = 0
        if should_transmit:
            t0 = time.perf_counter()
            tx_count = len(pending_tx)
            push_frames_batch_to_firebase(
                pending_frames=pending_tx,
                run_name=run_dir.name,
                processed=saved_idx,
                total_detections=total_detections,
            )
            pending_tx.clear()
            firebase_ms = (time.perf_counter() - t0) * 1000.0
            last_transmit_wall = now_tx

        total_ms = (time.perf_counter() - t_frame_start) * 1000.0
        wall_elapsed = time.perf_counter() - wall_start

        csv_rows.append({
            "frame": out_name,
            "drone_sec": round(pos_sec, 2),
            "human_detections": n_det,
            "max_conf": round(max_conf, 4),
            "transmitted_batch": tx_count,
        })
        latency_rows.append({
            "frame": out_name,
            "drone_sec": round(pos_sec, 2),
            "wall_sec": round(wall_elapsed, 2),
            "infer_ms": round(infer_ms, 2),
            "draw_write_ms": round(draw_write_ms, 2),
            "firebase_ms": round(firebase_ms, 2),
            "total_ms": round(total_ms, 2),
            "detections": n_det,
            "transmitted_batch": tx_count,
        })

        print(
            f"[live] {out_name} (drone={pos_sec:.1f}s wall={wall_elapsed:.1f}s) | "
            f"infer={infer_ms:.1f}ms draw={draw_write_ms:.1f}ms "
            f"firebase={firebase_ms:.1f}ms total={total_ms:.1f}ms | det={n_det} tx_batch={tx_count}",
            flush=True,
        )

    # Flush any remaining inferenced frames when the video ends
    if pending_tx:
        t0 = time.perf_counter()
        tx_count = len(pending_tx)
        push_frames_batch_to_firebase(
            pending_frames=pending_tx,
            run_name=run_dir.name,
            processed=saved_idx,
            total_detections=total_detections,
        )
        pending_tx.clear()
        print(f"[live] flushed final {tx_count} frame(s) to Firebase in {(time.perf_counter() - t0) * 1000.0:.1f}ms", flush=True)
finally:
    stream.stop()

csv_path = run_dir / "detections_summary.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["frame", "drone_sec", "human_detections", "max_conf", "transmitted_batch"])
    writer.writeheader()
    writer.writerows(csv_rows)

latency_csv_path = run_dir / "latency_log.csv"
with open(latency_csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["frame", "drone_sec", "wall_sec", "infer_ms", "draw_write_ms", "firebase_ms", "total_ms", "detections", "transmitted_batch"],
    )
    writer.writeheader()
    writer.writerows(latency_rows)

live_ref.update({
    "total_input": len(csv_rows),
    "status": "completed",
})

print(f"Finished! Streamed {len(csv_rows)} live frames to Firebase RTDB + saved CSVs to {run_dir}", flush=True)
