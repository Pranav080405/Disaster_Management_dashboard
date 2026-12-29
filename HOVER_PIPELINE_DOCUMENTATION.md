# HOVER — Comprehensive Pipeline Architecture & Technical Reference

**Product Name:** **HOVER** — *Help Operations via Video Edge Real-time analytics*  
**Repository:** `https://github.com/Pranav080405/Disaster_Management_dashboard` (`main` branch)  
**Direct APK Download (Public):** `https://github.com/Pranav080405/Disaster_Management_dashboard/releases/latest/download/HOVER-debug.apk`

---

## 1. Executive Summary

**HOVER** is a modular, privacy-preserving, real-time aerial analytics and streaming platform designed for disaster response and field operations. It runs YOLO object detection at the edge—either on a **Raspberry Pi 4B** (`pi/`) or in **Google Colab** (`colab/`)—and streams `640×640` annotated frames and optional EXIF GPS telemetry (`Lat`, `Lon`, `Alt`) directly to a **frozen native Android APK** (`app/`).

### Core Design Guarantees
1. **Zero Cloud Frame Storage:** Annotated images and detections never touch Cloudflare Workers KV, Firebase, or any third-party cloud database. Frames remain strictly on the edge device's local disk/RAM and are served directly over an authenticated **ngrok HTTPS tunnel** (`Authorization: Bearer <API_SECRET>`). Cloudflare Workers KV stores **only** the ephemeral `{tunnel_url, status, updated_at}` discovery pointer.
2. **Frozen Android Client / Modular Edge Backend:** All dataset selection (video vs. RGB image folders), model weights, class filtering, confidence thresholds, and box labels live exclusively in the edge script (`pi/` or `colab/`). Switching from cattle video to human flood footage or Parrot Sequoia aerial RGB imagery requires **zero changes or rebuilds** of `HOVER-debug.apk`.
3. **Bandwidth & Edge-CPU Optimized:** Frames are resized to `640×640` (letterboxed with `#010409` padding), video decoding skips non-sampled frames via `cv2.VideoCapture.grab()`, and `/api/latest` paginates responses (`MAX_BATCH_FRAMES = 10` on Pi) so both ngrok's 1 GB monthly quota and the Android client's `10s` HTTP timeout are respected.

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Edge["Edge Compute Node (Raspberry Pi 4B or Google Colab)"]
        A["Input Auto-Discovery<br/>Video (.mp4/.avi/...) OR RGB Images (.JPG/.jpg)"] --> B["Pre-Resize (640x640 Letterbox)<br/>+ EXIF GPS Extraction (lat, lon, alt)"]
        B --> C["YOLO Inference<br/>(Local .pt Offline or HF Cache)"]
        C --> D["Draw Boxes + Tag (C/P)<br/>+ 'Detections: N' Pill"]
        D --> E["Local Run Output Folder<br/>frame_XXXX.jpg, frames_meta.jsonl,<br/>CSVs & latency_log.txt"]
        D --> F["RunFrameStore / Ring Buffer<br/>(RAM + Disk Fallback)"]
        F --> G["FastAPI + Uvicorn<br/>127.0.0.1:8000 (Bearer Auth)"]
    end

    G --> H["ngrok HTTPS Tunnel"]
    H -->|"PUT tunnel_url + status only"| I["Cloudflare Workers KV<br/>(DISASTER_KV)"]
    I -->|"1. GET worker pointer"| J["Frozen HOVER Android App<br/>(OkHttp + DoH ResilientDns)"]
    H -->|"2. GET /api/latest?since=N every 1.5s"| J
    J --> K["DashboardViewModel<br/>3s Playback, Prev/Next, Pause/Resume,<br/>1x-5x Zoom, Landscape + Fullscreen, GPS Bar"]
```

---

## 3. Repository Structure

```text
Disaster_Management_dashboard/
├── .github/workflows/build-apk.yml          # CI: JDK 17 + Gradle 8.9 -> Artifact + Latest Release APK
├── app/
│   ├── build.gradle.kts                     # Compose BOM 2024.10.01, lifecycle-viewmodel-ktx, Coil, OkHttp
│   ├── proguard-rules.pro
│   └── src/main/
│       ├── AndroidManifest.xml              # configChanges prevents rotation reset; Internet permissions
│       ├── java/com/disaster/dashboard/
│       │   └── MainActivity.kt              # DashboardViewModel, ResilientDns, Compose UI (Portrait/Landscape)
│       └── res/
│           ├── drawable-nodpi/
│           │   ├── evade_logo.png           # 256x256 header logo
│           │   └── evade_icon_full.png      # 512x512 adaptive icon foreground
│           ├── mipmap-anydpi-v26/           # Adaptive launcher icon XMLs (API 26+)
│           ├── mipmap-{mdpi..xxxhdpi}/      # Standard & round launcher PNGs (API 24+)
│           └── values/
│               ├── colors.xml               # #0EA5E9 adaptive icon background
│               ├── strings.xml              # app_name = HOVER
│               └── themes.xml               # Dark status/nav bar theme
├── cloudflare/
│   └── worker.js                            # Cloudflare Worker pointer reading DISASTER_KV
├── colab/
│   └── disaster_colab_firebase.py           # Google Colab GPU/Drive edge pipeline
├── pi/
│   ├── hover_pi.py                          # Unified Raspberry Pi 4B edge pipeline (Python 3.9+)
│   ├── cattle.py                            # Launcher: cattle_dataset.mp4 + cattle_best.pt
│   ├── people.py                            # Launcher: people_dataset.mp4 + people_best.pt
│   └── parrot.py                            # Launcher: Parrot Sequoia RGB images + people_best.pt
├── build.gradle.kts
├── gradle.properties
├── settings.gradle.kts
├── README.md
└── HOVER_PIPELINE_DOCUMENTATION.md          # This document
```

---

## 4. Edge Pipeline — Raspberry Pi 4B (`pi/`)

The Raspberry Pi implementation is split into one shared engine ([`pi/hover_pi.py`](pi/hover_pi.py)) and three lightweight preset launchers ([`pi/cattle.py`](pi/cattle.py), [`pi/people.py`](pi/people.py), [`pi/parrot.py`](pi/parrot.py)) with zero duplicated logic.

### 4.1 Python 3.9.12 Compatibility
- Uses `from __future__ import annotations` and explicit `typing` generics (`Optional`, `Deque`, `Dict`, `List`, `Set`, `Tuple`, `Union`) everywhere—including FastAPI endpoint signatures (`authorization: Optional[str] = Header(default=None)`)—avoiding Python 3.10+ `X | Y` union `TypeError`s on `pyenv` Python `3.9.12`.
- Lazy imports `torch` and `ultralytics.YOLO` inside `run_pipeline()` only when running inference, so `--help` and `--serve-latest` start instantly and save ~500 MB of Pi RAM.

### 4.2 Preset Configurations (`PRESETS`)

| Preset / Script | Default Input Path | Local Offline Weights | Hugging Face Fallback | Classes | Tag | `conf` | `iou` | `imgsz` | Box / Scale |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`cattle.py`** (`cattle`) | `/home/pi4b/PiProjects/disaster_management/disaster_datasets/cattle_dataset.mp4` | `/home/pi4b/PiProjects/disaster_management/weights/cattle_best.pt` | `nsagatov1/cattle-detection-yolov8` (`best.pt`) | All (`None`) | `C` | `0.05` | `0.50` | `640` | `2` / `0.55` |
| **`people.py`** (`people`) | `/home/pi4b/PiProjects/disaster_management/disaster_datasets/people_dataset.mp4` | `/home/pi4b/PiProjects/disaster_management/weights/people_best.pt` | `dronefreak/visdrone-yolo11n` (`best.pt`) | `pedestrian`, `people`, `person` | `P` | `0.20` | `0.50` | `640` | `1` / `0.35` |
| **`parrot.py`** (`parrot`) | `/home/pi4b/PiProjects/crop_seg/Datasets/Parrot Sequioa_NRSC` | `/home/pi4b/PiProjects/disaster_management/weights/people_best.pt` | `dronefreak/visdrone-yolo11n` (`best.pt`) | `pedestrian`, `people`, `person` | `P` | `0.20` | `0.50` | `640` | `1` / `0.35` |

### 4.3 Offline-First Weight Resolution (`resolve_weights_path`)
1. Checks if `local_weights_path` exists on disk. If present, returns it immediately with **zero** Hugging Face network calls.
2. If missing, lazily imports `huggingface_hub.hf_hub_download`, downloads `best.pt`, and copies it (`shutil.copy2`) into `/home/pi4b/PiProjects/disaster_management/weights/` so all subsequent runs work offline.

### 4.4 Input Source Auto-Discovery (`discover_input_source`)
- If `input_path` is a folder, scans top-level files only (ignoring subdirectories such as `incremental_mosaic_results`):
  1. **Video Mode:** If any video file (`.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`, `.ts`, `.webm`) exists, uses the preferred filename (if specified) or the first sorted video.
  2. **RGB Image Fallback Mode:** If no video is found, ignores video-to-frame extraction and selects RGB images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), strictly ignoring multispectral `.TIF` bands and `.dat` files. When `*_RGB.*` files exist (such as Parrot Sequoia `IMG_*_RGB.JPG`), those are prioritized over untagged images.

### 4.5 CPU & Bandwidth Optimizations
- **`LiveVideoStream` Frame Skipping:** Instead of decoding 30 FPS continuously in a background thread, uses `cap.grab()` to advance through intermediate frames without full color decoding and calls `cap.retrieve()` only when the next `INFER_INTERVAL_S` (`1.0s`) timestamp is reached.
- **`640×640` Pre-Inference Letterbox (`resize_with_letterbox`):**
  - When `imgsz <= 640` (default for all Pi presets), resizes and letterboxes each frame onto a `640×640` `#010409` canvas **before** `model.predict()`, dramatically reducing Ultralytics preprocessing overhead on Pi 4B CPU.
  - When `--imgsz > 640` (e.g., `--imgsz 1280`) is passed, inference runs on the original frame and bounding boxes `(x1, y1, x2, y2)` are mapped accurately onto the `640×640` letterboxed canvas before drawing boxes, tags, and the `"Detections: N"` badge.

### 4.6 EXIF GPS Metadata Extraction (`extract_gps_metadata`)
- For RGB images (`LiveImageStream`), reads EXIF GPS tags via Pillow (`im.getexif().get_ifd(0x8825)` with legacy `im._getexif()` fallback):
  - Parses `GPSLatitude` / `GPSLatitudeRef` (`N`/`S`) → `lat` (6 decimal places)
  - Parses `GPSLongitude` / `GPSLongitudeRef` (`E`/`W`) → `lon` (6 decimal places)
  - Parses `GPSAltitude` / `GPSAltitudeRef` (`1` = negative) → `alt` (meters, 2 decimal places)
  - Handles both `IFDRational` and `(num, den)` tuple rationals safely; returns `None` for any unavailable field (and for all video frames).

### 4.7 Disk-Backed `RunFrameStore` & Output Layout
Each run writes to `/home/pi4b/PiProjects/disaster_management/output/<YYYY-MM-DD_HH-MM-SS>/` (IST `UTC+05:30`):
```text
<run_dir>/
├── frame_0001.jpg                   # 640x640 annotated JPEG (quality=88)
├── frame_0002.jpg
├── frames_meta.jsonl                # Per-frame JSON metadata (frame, detections, lat, lon, alt, timestamp)
├── detections_summary.csv           # frame, drone_sec, detections, max_conf, lat, lon, alt
├── tunnel_url.txt                   # Active ngrok URL for this run
└── latency_logs/
    ├── latency_log.csv              # Per-frame breakdown
    └── latency_log.txt              # Startup + Min/Avg/P50/P95/Max/Sum/Share% + Throughput summary
```
- **Memory + Disk Serving:** Recent frames (`MEMORY_CACHE_MAX = 60`) are served directly from RAM (`image_b64` encoded at quality `75`). Any older frame (`frame > since` not in RAM) is loaded dynamically from `<run_dir>/frame_XXXX.jpg` on disk, so frames are **never** lost if a mobile client connects late.
- **Batched Polling:** `GET /api/latest?since=N` returns at most `MAX_BATCH_FRAMES = 10` frames per request so catching up never exceeds Android OkHttp's `10s` `readTimeout`.
- **Replay Mode (`--serve-latest`):** Loads the latest IST folder in `output/` directly from disk and serves it over FastAPI + ngrok + KV without running inference or loading PyTorch.

### 4.8 Latency Instrumentation (`format_latency_report`)
- **Startup Stages:** `api_server_start`, `ngrok_tunnel_start`, `kv_publish`, `model_weights_resolve`, `model_yolo_load`, and `video_capture_open` / `dataset_rgb_scan`.
- **Per-Frame Stages:** `skip_ms` (video) or `meta_ms` (image EXIF), `read_ms`, `infer_ms`, `draw_ms` (includes pre-resize when enabled), `write_ms`, `encode_ms`, `total_ms`, and `wall_ms`.
- **Summary Table:** Prints and saves `Min`, `Avg`, `P50`, `P95`, `Max`, `Sum(ms)`, `Share%`, and overall throughput (`fps`).

### 4.9 Pi CLI Flags & Environment Variables
- **Secrets (env vars or edit top of `pi/hover_pi.py`):** `NGROK_AUTHTOKEN`, `CF_API_TOKEN`, `API_SECRET`, optional `NGROK_DOMAIN`, `CF_ACCOUNT_ID`, `CF_NAMESPACE_ID`.
- **CLI Flags:** `--preset {cattle,people,parrot}`, `--input`, `--weights`, `--tag`, `--conf`, `--iou`, `--imgsz`, `--interval`, `--output-root`, `--port`, `--no-realtime`, `--exit-when-done`, `--serve-latest`.
- **Graceful Shutdown:** Traps `SIGINT` (`Ctrl+C`) and `SIGTERM`, publishes `status: "offline"` (clearing `tunnel_url`) to Cloudflare KV, disconnects ngrok, and stops Uvicorn.

---

## 5. Edge Pipeline — Google Colab (`colab/disaster_colab_firebase.py`)

[`colab/disaster_colab_firebase.py`](colab/disaster_colab_firebase.py) mirrors the same API contract and output format for GPU-accelerated Colab runs using Google Drive:
- **Section 3 Modular Config:** Configured for `MODEL_HF_REPO = "nsagatov1/cattle-detection-yolov8"`, `LABEL_TAG = "C"`, `CONF_THRESHOLD = 0.05`, `IMG_SIZE = 1280`, `OUTPUT_SIZE = (640, 640)`, `input_dir = /content/drive/MyDrive/kerala_flood_dataset`, `PREFERRED_VIDEO_NAME = "cattle_dataset.mp4"`, automatically migrating `/content/drive/MyDrive/kerala_datatset_output_folder` → `/content/drive/MyDrive/disaster_dataset_output_folder` if present.
- **Video or RGB Images:** Uses `LiveDroneStream` (wall-clock paced thread) when a video is present, or `LiveImageStream` (with `extract_gps_metadata`) when a folder contains only RGB images (e.g., `parrot_images_full`).
- **In-Memory Ring Buffer:** `deque(maxlen=60)` served via FastAPI `/api/latest?since=<int>`.

---

## 6. Tunnel & Discovery Contract

### 6.1 Cloudflare Worker (`cloudflare/worker.js`)
- Binds KV namespace `c9778601aaa0482da2535d3ad2f0284d` as `DISASTER_KV`.
- On `GET`, reads key `latest_tunnel_url` (`{ cacheTtl: 30 }`) and responds with `Cache-Control: no-store` (defaulting to `{"tunnel_url": "", "status": "offline"}` if missing).

### 6.2 Edge FastAPI Endpoint (`GET /api/latest`)
- **Query:** `since` (`int >= 0`, default `0`)
- **Header:** `Authorization: Bearer <API_SECRET>` (returns HTTP `401` if invalid/missing)
- **Response JSON:**
  ```json
  {
    "run_name": "2026-12-29_14-30-00",
    "status": "running_inference",
    "latest_frame": 12,
    "processed": 12,
    "total_detections": 19,
    "frames": [
      {
        "frame": 12,
        "frame_name": "frame_0012.jpg",
        "detections": 2,
        "max_conf": 0.7812,
        "lat": 17.385044,
        "lon": 78.486671,
        "alt": 542.5,
        "image_b64": "<base64 JPEG>",
        "timestamp": "2026-12-29T14:30:12+05:30"
      }
    ]
  }
  ```

---

## 7. Frozen Android Client (`app/` — `HOVER-debug.apk`)

### 7.1 Branding & Visual Layout
- **Title & Subtitle:** Displays `evade_logo.png` alongside **HOVER** and **Help Operations via Video Edge Real-time analytics** (no tagline; `app_name = HOVER` in `strings.xml`).
- **Portrait Mode:** Header on top, `ViewerPanel` (`weight(1f)`) in the center, and `ControlsPanel` at the bottom.
- **Landscape Mode:** Removes the top header bar so `ViewerPanel` spans full screen height on the left, while a `210.dp` scrollable right sidebar houses the compact header, frame caption, `Prev`/`Next`, `Pause`/`Resume`, and vertical `Lat`/`Lon`/`Alt` telemetry cards.
- **One-Tap Fullscreen:** `Expand` / `Show Panel` button at the top-right corner of `ViewerPanel` hides all surrounding bars (kept clear of the top-left `"Detections: N"` overlay).

### 7.2 State Persistence Across Rotation (`DashboardViewModel` + `AndroidManifest.xml`)
- `MainActivity` sets `android:configChanges="orientation|screenSize|screenLayout|smallestScreenSize|keyboardHidden"` so rotating between portrait and landscape never destroys the Compose UI or resets zoom/dialog state.
- `DashboardViewModel` (`AndroidViewModel`) owns the OkHttp polling loop (`1.5s`), 3-second auto-advance playback loop, `cachedFrames`, `lastFrameNum`, `selectedIndex`, `autoFollowLive`, and `isFullscreenViewer`—ensuring configuration changes never reset playback to frame 1 or re-download frames over ngrok.

### 7.3 Playback, Zoom, Offline State & Telemetry
- **Playback:** Auto-advances `selectedIndex += 1` every `3000ms` while `autoFollowLive == true`. `Prev` and `Next` are gated (`enabled = !autoFollowLive`). Caption displays `frame <index>/<total>` (with `max_conf` removed).
- **Zoomable Viewer (`ZoomableFrameImage`):** Decodes `image_b64` safely, supports `1x–5x` pinch-to-zoom, pan, and double-tap reset. When the edge tunnel is offline or not transmitting, `ViewerPanel` displays **`offline`**.
- **Conditional Telemetry Bar:** Displays `Lat: <6 decimals>`, `Lon: <6 decimals>`, and `Alt: <1 decimal>m` (formatted with `Locale.US`) when present in JSON; leaves `Lat:`, `Lon:`, and `Alt:` blank whenever unavailable (`null`).
- **Resilient DNS (`ResilientDns`):** Falls back to Cloudflare (`1.1.1.1/dns-query`) and Google (`8.8.8.8/resolve`) DNS-over-HTTPS if device DNS throws `UnknownHostException`. Sends `ngrok-skip-browser-warning: true` on edge requests.

---

## 8. Automated CI/CD & Public APK Distribution

[`.github/workflows/build-apk.yml`](.github/workflows/build-apk.yml) triggers on every push to `main` or `master` (and manual `workflow_dispatch`):
1. Sets up JDK 17 (Temurin) and Gradle `8.9`.
2. Runs `gradle assembleDebug --no-daemon`.
3. Uploads `app/build/outputs/apk/debug/app-debug.apk` as the Actions artifact `disaster-management-apk`.
4. Copies the APK to `HOVER-debug.apk` and overwrites it on the `latest` GitHub Release (`gh release upload latest HOVER-debug.apk --clobber`), enabling **one-click public downloads** from any browser or GitHub account without requiring login.

---

## 9. Quick Start Commands (Raspberry Pi 4B)

```bash
# 1. Pull latest code & install missing Pi packages (Python 3.9.12)
cd /home/pi4b/PiProjects/disaster_management/Disaster_Management_dashboard
git pull
/home/pi4b/.pyenv/versions/3.9.12/bin/python -m pip install fastapi uvicorn pyngrok

# 2. Export credentials (or set defaults in pi/hover_pi.py)
export NGROK_AUTHTOKEN="your_ngrok_authtoken"
export CF_API_TOKEN="your_cloudflare_api_token"
export API_SECRET="your_api_secret"

# 3. Run any preset (640x640 pre-resize & imgsz=640 by default)
/home/pi4b/.pyenv/versions/3.9.12/bin/python pi/cattle.py
/home/pi4b/.pyenv/versions/3.9.12/bin/python pi/people.py
/home/pi4b/.pyenv/versions/3.9.12/bin/python pi/parrot.py

# Optional: stream the latest saved output folder without running inference
/home/pi4b/.pyenv/versions/3.9.12/bin/python pi/hover_pi.py --serve-latest
```

---

## 10. Commit History (Recent Milestones)

| Commit | Summary |
| :--- | :--- |
| `7b7ff4b` | Default Pi presets to `imgsz=640` with `640×640` pre-inference resize |
| `a6aa196` | Add Raspberry Pi HOVER edge pipeline (`cattle`, `people`, `parrot`) with Python 3.9 support and latency logs |
| `c46996b` | Rebrand to **HOVER** and display simple `offline` status in viewer |
| `a7d3e96` | Remove `max_conf` & tagline from UI; switch Colab to modular cattle detector |
| `e869880` | Extract EXIF GPS (`lat`, `lon`, `alt`) and display in telemetry bar when available |
| `62f123c` | Publish APK to `latest` GitHub Release for public one-click download |
| `2f9d0dc` | Add RGB image fallback + `640×640` resize, and fix landscape/orientation state via `DashboardViewModel` |
| `bc902c3` | Fix adaptive launcher icon foreground and remove ISRO logo |
| `1785342` | Bright app icon and Pause/Resume + Prev/Next gating |
| `2ebc014` | Switch edge tunnel from Cloudflare Quick Tunnel to `ngrok` with health check |
| `9274c4c` | Add DoH DNS fallback (`1.1.1.1` / `8.8.8.8`) in Android `OkHttpClient` |
| `3132e1a` | Fix Uvicorn background thread signal error and wait for port `8000` readiness |
