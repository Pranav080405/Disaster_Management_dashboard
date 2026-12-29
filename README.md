# HOVER
**Help Operations via Video Edge Real-time analytics**

A modular real-time aerial object-detection system for disaster response with **zero cloud frame storage**. Sensitive annotated frames stay strictly in Colab's local memory (`deque(maxlen=60)`) and Google Drive, resized to `640×640` and streamed directly to the frozen Android app over an authenticated **ngrok HTTPS tunnel**. Datasets (video or RGB images) and YOLO models are switched purely in Colab without modifying the Android APK. **Cloudflare Workers KV** is used solely for tunnel URL discovery.

---

## Architecture

```text
┌────────────────────────────────────┐
│ Google Colab (Edge Pipeline)       │
│ • Video stream OR RGB image folder │
│ • Configurable YOLO model @ 1 FPS  │
│ • 640×640 letterbox + overlay      │
│ • In-memory deque(maxlen=60)       │
│ • FastAPI /api/latest?since=<int>  │
│ • ngrok HTTPS Tunnel               │
└───────────┬──────────────┬─────────┘
            │              │
   PUT tunnel_url only     │ Direct HTTPS stream
   (no frames stored)      │ (Authorization: Bearer API_SECRET)
            ▼              │
┌────────────────────┐     │
│ Cloudflare KV +    │     │
│ Worker (DISASTER_KV│     │
└───────────┬────────┘     │
            │              │
   1. Discover URL         │ 2. Poll new frames
            ▼              ▼
┌────────────────────────────────────┐
│ Android App (Jetpack Compose APK)  │
│ • Polls /api/latest every 1.5s     │
│ • Sequential 3s LIVE playback      │
│ • Pinch-to-zoom (1x–5x) & Prev/Next│
└────────────────────────────────────┘
```

---

## Repository Structure

```text
Disaster_Management_dashboard/
├── .github/workflows/build-apk.yml          # Automated APK build (JDK 17, Gradle 8.9)
├── app/
│   ├── build.gradle.kts
│   └── src/main/
│       ├── AndroidManifest.xml
│       ├── java/com/disaster/dashboard/
│       │   └── MainActivity.kt              # Two-step Worker + Tunnel OkHttp poller & UI
│       └── res/                             # Adaptive launcher icon & theme
├── cloudflare/
│   └── worker.js                            # Cloudflare Worker pointer (reads DISASTER_KV)
├── colab/
│   └── disaster_colab_firebase.py           # Colab edge pipeline (FastAPI + ngrok + KV)
├── pi/
│   ├── hover_pi.py                          # Unified Raspberry Pi edge pipeline (Python 3.9+)
│   ├── cattle.py                            # Cattle video preset launcher
│   ├── people.py                            # People video preset launcher
│   └── parrot.py                            # Parrot Sequoia RGB image preset launcher
└── README.md
```

---

## Setup Guide

### 1. Deploy the Cloudflare Worker (`cloudflare/worker.js`)
1. In the **Cloudflare Dashboard**, go to **Workers & Pages → Create Worker**.
2. Paste the contents of [`cloudflare/worker.js`](cloudflare/worker.js) and deploy.
3. Open your Worker's **Settings → Bindings → Add Binding → KV Namespace**:
   * **Variable name:** `DISASTER_KV` *(required)*
   * **KV Namespace:** Select your namespace (`c9778601aaa0482da2535d3ad2f0284d`).
4. Copy your permanent Worker URL (e.g., `https://disaster-pointer.<subdomain>.workers.dev`).

### 2. Create a Cloudflare API Token (for Colab KV Writes)
1. In Cloudflare Dashboard → **My Profile → API Tokens → Create Token**.
2. Grant **Account → Workers KV Storage → Edit** permission for your account (`455e2c0f47fd8141768a075e226f0cc9`).
3. Copy the token for `CF_API_TOKEN`.

### 3. Install the Android APK
1. Download **`HOVER-debug.apk`** directly from [**Releases (Latest)**](https://github.com/Pranav080405/Disaster_Management_dashboard/releases/latest/download/HOVER-debug.apk) (or from the **Actions → Build Android APK** `disaster-management-apk` artifact if signed into GitHub).
2. Install the APK on your Android phone.
3. Open **HOVER**, tap **Config**, and enter:
   * **Worker Pointer URL:** Your permanent `*.workers.dev` URL
   * **API Secret:** The same `API_SECRET` string you set in Colab

### 4. Run the Colab Edge Pipeline
1. Get a free **ngrok authtoken** from [dashboard.ngrok.com](https://dashboard.ngrok.com/get-started/your-authtoken) (optionally claim a free static domain under **Domains**).
2. Open [`colab/disaster_colab_firebase.py`](colab/disaster_colab_firebase.py) in Google Colab.
3. Set `NGROK_AUTHTOKEN`, `CF_API_TOKEN`, and `API_SECRET` at the top of the script (and optional `NGROK_DOMAIN` if you claimed one). `CF_ACCOUNT_ID` and `CF_NAMESPACE_ID` are pre-filled.
4. Run the cell. Colab will start FastAPI on `127.0.0.1:8000`, open an ngrok HTTPS tunnel (verifying `/api/latest` responds before proceeding), publish the URL to Workers KV, and stream 1 FPS YOLO detections directly to your phone.

### 5. Run on Raspberry Pi (`pi/`)
1. Install Python dependencies in your Pi environment (Python 3.9.12+ supported):
   ```bash
   pip install ultralytics fastapi uvicorn requests pyngrok pillow opencv-python-headless numpy huggingface_hub
   ```
2. Export your secrets (or edit the top of `pi/hover_pi.py`):
   ```bash
   export NGROK_AUTHTOKEN="your_ngrok_authtoken"
   export CF_API_TOKEN="your_cloudflare_api_token"
   export API_SECRET="your_api_secret"
   ```
3. Run any preset directly (loads local offline weights from `/home/pi4b/PiProjects/disaster_management/weights/` if present, writes `640×640` annotated frames to `/home/pi4b/PiProjects/disaster_management/output/<YYYY-MM-DD_HH-MM-SS>/`, and saves detailed latency stats to `latency_logs/latency_log.txt`):
   ```bash
   python pi/cattle.py
   python pi/people.py
   python pi/parrot.py
   ```
   Optional flags: `--imgsz 1280` (higher resolution if needed; default is `640` with `640×640` pre-resize for Pi 4B CPU speed), `--serve-latest` (re-serve the latest IST output folder without re-running inference), `--no-realtime`.
