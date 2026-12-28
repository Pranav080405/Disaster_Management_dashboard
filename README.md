# Disaster Management Dashboard (Zero-Cloud-Storage Live Stream + Android APK)

A real-time aerial human-detection system for disaster response. A Google Colab edge script simulates a live drone video feed, runs **YOLO11n** (`dronefreak/visdrone-yolo11n`) human detection at **1 FPS**, serves annotated frames directly from an **in-memory FastAPI ring buffer** over an ephemeral **Cloudflare Quick Tunnel**, and publishes **only the active tunnel URL** to **Cloudflare Workers KV** for discovery by a native **Android APK** built automatically via **GitHub Actions**.

> **Zero-Cloud-Storage Privacy Model:** Sensitive annotated frames (`image_b64`) are kept strictly in RAM on the Colab edge runtime (`collections.deque(maxlen=60)`) and streamed over HTTPS directly to authenticated clients (`Authorization: Bearer <API_SECRET>`). No frame data is ever written to any cloud database or object bucket.

---

## How It Works

```text
┌────────────────────────────────────┐        1. Discovers tunnel_url         ┌────────────────────────────────────┐
│  Google Colab (Edge + FastAPI)     │ ──── PUT {tunnel_url, status} ─────▶   │  Cloudflare Workers KV + Worker    │
│                                    │         (URL pointer only)             │                                    │
│ • LiveDroneStream @ real-time FPS  │                                        │ • KV key: latest_tunnel_url        │
│ • Samples & infers YOLO11n @ 1 FPS │                                        │ • Binding: DISASTER_KV             │
│ • In-memory deque(maxlen=60)       │                                        │ • GET / returns JSON (no-store)    │
│ • FastAPI /api/latest?since=<int>  │                                        └─────────────────┬──────────────────┘
│ • cloudflared Quick Tunnel (HTTPS) │                                                          │
└─────────────────▲──────────────────┘                                                          │
                  │                                                                             │
                  │                   2. Polls $tunnelUrl/api/latest?since=$lastFrame           │
                  └─────────────────────── every 1.5s (Bearer API_SECRET) ──────────────────────┴───────┐
                                                                                                        │
                                                                                         ┌──────────────▼──────────────┐
                                                                                         │     Android App (APK)       │
                                                                                         │                             │
                                                                                         │ • Fetches Worker pointer    │
                                                                                         │ • Appends only new frames   │
                                                                                         │ • Plays frames @ 3s step    │
                                                                                         │ • Pinch-to-zoom (1x–5x)     │
                                                                                         └─────────────────────────────┘
```

### Key Design Choices
* **Zero Cloud Persistence for Frames:** Frames reside only in a thread-safe `collections.deque(maxlen=60)` in Colab memory (plus local Google Drive archival logs/JPEGs if running locally on Drive).
* **Incremental Cursor Polling (`?since=<int>`):** The Android app requests only frames newer than its last received frame index, avoiding redundant downloads and preventing payload growth over long runs.
* **Bearer Token Protection:** Every request to `/api/latest` requires `Authorization: Bearer <API_SECRET>` validated with constant-time `hmac.compare_digest`.
* **Automatic Tunnel Re-Discovery:** When a Quick Tunnel expires or restarts, the Android client automatically re-queries `WORKER_POINTER_URL` to pick up the new `trycloudflare.com` URL.
* **Sequential Live Playback:** When **LIVE** mode is active, the dashboard steps through received frames one by one at **3-second intervals** without skipping frames.
* **Web Dashboard + Android APK:** View the stream either in the native Android APK or in any desktop/mobile browser via **`https://<your-worker>.workers.dev/dashboard`** (permanent URL) or directly at **`https://<tunnel>.trycloudflare.com/`** — both protected by `API_SECRET`.
* **Image Metadata & Leaflet Flightpath Demonstrator:** A smaller Metadata / Map panel displays all available per-frame metadata (`resolution`, `drone_sec`, `infer_ms`, `jpeg_bytes`, `model`, `gps`) alongside a **Map (Leaflet)** tab (using real **Leaflet.js** in the web dashboard and a Compose Canvas preview in the Android app) ready to plot live drone position and flightpath from `frame.metadata.gps`.

---

## Repository Structure

```text
Disaster_Management_dashboard/
├── .github/workflows/
│   └── build-apk.yml                         # GitHub Actions workflow to build app-debug.apk
├── app/
│   ├── build.gradle.kts                      # Android app dependencies (Compose, Coil, OkHttp)
│   └── src/main/
│       ├── AndroidManifest.xml               # Internet permissions & launcher icon config
│       ├── java/com/disaster/dashboard/
│       │   └── MainActivity.kt               # Single-screen Jetpack Compose viewer app
│       └── res/
│           ├── drawable/                     # Adaptive launcher icon vector layers
│           ├── mipmap-anydpi-v26/            # Adaptive icon XMLs (API 26+)
│           ├── mipmap-xxxhdpi/               # PNG fallback icons (API 24–25)
│           └── values/                       # App name & dark theme
├── cloudflare/
│   └── worker.js                             # Minimal Cloudflare Worker reading DISASTER_KV
├── colab/
│   └── disaster_colab_firebase.py            # Colab inference, FastAPI server & Quick Tunnel script
├── build.gradle.kts
├── gradle.properties
├── settings.gradle.kts
└── README.md
```

---

## Step 1: Cloudflare Workers KV & Pointer Worker Setup

1. Log in to the [Cloudflare Dashboard](https://dash.cloudflare.com).
2. Create a **Workers KV Namespace** (**Storage & Databases → Workers KV → Create**), e.g. `DISASTER_TUNNEL_KV`, and copy its **Namespace ID** (`CF_NAMESPACE_ID`).
3. Copy your **Account ID** (`CF_ACCOUNT_ID`) from the Cloudflare Dashboard URL or Workers overview sidebar.
4. Create an **API Token** (**My Profile → API Tokens → Create Token**) with **Account → Workers KV Storage → Edit** permission (`CF_API_TOKEN`).
5. Create a **Cloudflare Worker** (**Workers & Pages → Create → Create Worker**):
   * Paste the contents of [`cloudflare/worker.js`](cloudflare/worker.js) and deploy.
   * Go to **Settings → Variables & Secrets → KV Namespace Bindings → Add binding**:
     * **Variable name:** `DISASTER_KV` *(required exact binding name)*
     * **KV namespace:** select `DISASTER_TUNNEL_KV`
   * Note your permanent Worker URL (e.g., `https://disaster-pointer.<subdomain>.workers.dev`). This is your `WORKER_POINTER_URL`.

---

## Step 2: Download & Install the Android APK

GitHub Actions automatically builds `app-debug.apk` on every push to `main` (using JDK 17 and Gradle 8.9).

1. Open the **Actions** tab in this GitHub repository.
2. Click the latest **Build Android APK** workflow run.
3. Under **Artifacts**, download **`disaster-management-apk`**.
4. Unzip and install `app-debug.apk` on your Android phone (Android 7.0 / API 24 or higher).
5. Open **Disaster Management**, tap **Config** in the top-right corner, enter:
   * **`WORKER_POINTER_URL`**: your `https://...workers.dev` URL
   * **`API_SECRET`**: the shared secret string you will set in Colab
   and tap **Save**.

---

## Step 3: Run Inference & Streaming in Google Colab

1. Place your input video in Google Drive at:
   ```text
   /content/drive/MyDrive/kerala_flood_dataset/kerala.mp4
   ```
2. Open a Google Colab notebook (GPU runtime recommended under **Runtime → Change runtime type**).
3. Copy the contents of [`colab/disaster_colab_firebase.py`](colab/disaster_colab_firebase.py) into a Colab cell.
4. Fill in Section 3 with your credentials and chosen secret:
   ```python
   CF_ACCOUNT_ID = "your-cloudflare-account-id"
   CF_NAMESPACE_ID = "your-kv-namespace-id"
   CF_API_TOKEN = "your-cloudflare-api-token"
   API_SECRET = "your-strong-shared-secret"
   ```
5. Run the cell. The script starts FastAPI on `127.0.0.1:8000`, launches `cloudflared`, publishes the generated `https://*.trycloudflare.com` URL to Workers KV, and begins 1 FPS inference.

### What Colab Outputs Locally to Drive
In `/content/drive/MyDrive/kerala_datatset_output_folder/run_<YYYYMMDD_HHMMSS>/`:
* Annotated frames (`frame_0001.jpg`, `frame_0002.jpg`, ...)
* `detections_summary.csv` (`frame`, `drone_sec`, `human_detections`, `max_conf`)
* `latency_log.csv` (`frame`, `drone_sec`, `wall_sec`, `infer_ms`, `draw_write_ms`, `buffer_ms`, `total_ms`, `detections`)

---

## Troubleshooting

* **`Unauthorized (HTTP 401)` in the app:** `API_SECRET` in the app's **Config** dialog does not match `API_SECRET` in Colab.
* **`Stream is offline — waiting for Colab tunnel...`:** Either Colab has not published `latest_tunnel_url` yet, or the `DISASTER_KV` binding name on the Cloudflare Worker is not set to `DISASTER_KV`.
* **`Video file not found` in Colab:** Verify `kerala.mp4` exists at `/content/drive/MyDrive/kerala_flood_dataset/kerala.mp4` (or update `input_dir` / `video_path`).
