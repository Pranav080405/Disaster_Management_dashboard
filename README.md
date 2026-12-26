# Disaster Management Dashboard (Colab Live Inference + Android APK)

A real-time aerial human-detection system for disaster response. A Google Colab script simulates a live drone video feed, runs **YOLO11n** (`dronefreak/visdrone-yolo11n`) human detection at **1 FPS**, and streams annotated frames through **Firebase Realtime Database** (100% free Spark plan) to a native **Android APK** built automatically via **GitHub Actions**.

---

## How It Works

```text
┌───────────────────────────┐       Base64 JPEG batches       ┌──────────────────────────┐       Polls /disaster_live.json       ┌──────────────────────────┐
│   Google Colab (Edge)     │ ─────── every 3 seconds ──────▶ │ Firebase Realtime DB     │ ◀─────────── every 1.5s ──────────────▶ │   Android App (APK)      │
│                           │                                 │ (Free Spark Plan)        │                                         │                          │
│ • Reads video at live FPS │                                 │ • Stores run metadata    │                                         │ • Decodes Base64 JPEGs   │
│ • Samples & infers @ 1FPS │                                 │ • Stores frame_0001..N   │                                         │ • Plays frames @ 3s step │
│ • Saves CSVs to Drive     │                                 │   under /disaster_live   │                                         │ • Pinch-to-zoom & browse │
└───────────────────────────┘                                 └──────────────────────────┘                                         └──────────────────────────┘
```

### Key Design Choices
* **No Pre-Extraction Buffer:** `LiveDroneStream` in `colab/disaster_colab_firebase.py` reads the video in a background thread paced to real wall-clock time (`SIMULATE_REALTIME = True`), keeping only the latest frame so future frames are never read ahead of time.
* **1 FPS Inference + 3-Second Batch Transmission:** The edge loop samples and runs YOLO inference once every `1.0s`, queues the annotated frames, and pushes them in batches every `3.0s` (with a final flush when the video ends), so **zero frames are lost**.
* **Sequential Live Playback in the App:** When **LIVE** mode is active, the Android app steps through every received frame one by one at **3-second intervals** (`frame_0001.jpg`, `frame_0002.jpg`, ...) without skipping frames in a batch.
* **Free Firebase Spark Plan (No Storage Bucket Needed):** Frames are JPEG-compressed (`quality=75`) and Base64-encoded directly into Firebase Realtime Database, avoiding the Firebase Storage Blaze-plan requirement.
* **Zero-Config APK Builds:** The Android app does not require `google-services.json` at compile time—you enter your Firebase Realtime Database URL directly inside the app's **Config** dialog.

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
├── colab/
│   └── disaster_colab_firebase.py            # Google Colab inference & Firebase push script
├── build.gradle.kts
├── gradle.properties
├── settings.gradle.kts
└── README.md
```

---

## Step 1: Firebase Setup (One-Time, Free Spark Plan)

1. Go to [Firebase Console](https://console.firebase.google.com) and create a new project (or open an existing one).
2. Enable **Realtime Database**:
   * Go to **Build → Realtime Database → Create Database**.
   * Choose your region and select **Start in test mode** (or ensure `.read` is `true` in **Rules** so the Android app can read `/disaster_live.json`).
   * Copy your database URL from the top of the **Data** tab (e.g., `https://your-project-default-rtdb.firebaseio.com`).
3. Generate a Service Account key for Colab:
   * Go to **Project Settings (gear icon) → Service Accounts → Generate new private key**.
   * Save the downloaded JSON file to your Google Drive as:
     ```text
     /content/drive/MyDrive/firebase-key.json
     ```

---

## Step 2: Download & Install the Android APK

GitHub Actions automatically builds `app-debug.apk` on every push to `main` (using JDK 17 and Gradle 8.9).

1. Open the **Actions** tab in this GitHub repository.
2. Click the latest **Build Android APK** workflow run.
3. Under **Artifacts**, download **`disaster-management-apk`**.
4. Unzip the file to get `app-debug.apk` and transfer/install it on your Android phone (Android 7.0 / API 24 or higher).
   * If prompted by Android, allow installing from unknown sources (**Settings → Allow from this source**).
   * If Google Play Protect shows a prompt for self-built debug APKs, tap **More details → Install anyway**.
5. Open **Disaster Management** on your phone, tap **Config** in the top-right corner, paste your `FIREBASE_DB_URL`, and tap **Save**.

---

## Step 3: Run Inference in Google Colab

1. Place your input video in Google Drive at:
   ```text
   /content/drive/MyDrive/kerala_flood_dataset/kerala.mp4
   ```
2. Open a Google Colab notebook (enable a GPU runtime under **Runtime → Change runtime type** for faster inference, or run on CPU).
3. Copy the contents of [`colab/disaster_colab_firebase.py`](colab/disaster_colab_firebase.py) into a Colab cell.
4. Update `FIREBASE_DB_URL` with your Realtime Database URL:
   ```python
   FIREBASE_CRED_PATH = "/content/drive/MyDrive/firebase-key.json"
   FIREBASE_DB_URL = "https://your-project-default-rtdb.firebaseio.com"
   ```
5. Run the cell.

### What Colab Outputs
* **Live Console Logs:** Prints per-frame timing (`infer`, `draw`, `firebase`, `total`), detection count (`det`), drone timestamp (`drone=...s`), wall-clock elapsed time (`wall=...s`), and batch transmission size (`tx_batch`).
* **Google Drive Output Folder** (`/content/drive/MyDrive/kerala_datatset_output_folder/run_<YYYYMMDD_HHMMSS>/`):
  * Annotated frames (`frame_0001.jpg`, `frame_0002.jpg`, ...)
  * `detections_summary.csv` (`frame`, `drone_sec`, `human_detections`, `max_conf`, `transmitted_batch`)
  * `latency_log.csv` (`frame`, `drone_sec`, `wall_sec`, `infer_ms`, `draw_write_ms`, `firebase_ms`, `total_ms`, `detections`, `transmitted_batch`)

---

## Using the Android App

* **Header:** Displays the active `run_name`, run `status`, a `det: N` badge (highlighted red when humans are detected in the current frame), and the **Config** button.
* **Image Viewer:** Pinch to zoom (`1x`–`5x`), drag to pan, and double-tap to reset zoom.
* **Controls:**
  * **Prev / Next:** Manually step backward or forward through received frames (tapping **Prev** pauses live playback).
  * **LIVE / PAUSED:** Toggles automatic sequential 3-second playback across incoming frames.

---

## Configuration Reference (`colab/disaster_colab_firebase.py`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SIMULATE_REALTIME` | `True` | Paces video capture to real wall-clock recording speed. |
| `INFER_INTERVAL_S` | `1.0` | Seconds between sampled frames for YOLO inference (1 FPS). |
| `TRANSMIT_INTERVAL_S` | `3.0` | Seconds between Firebase batch uploads. |
| `FIREBASE_CRED_PATH` | `/content/drive/MyDrive/firebase-key.json` | Path to Firebase Service Account JSON in Drive. |
| `FIREBASE_DB_URL` | — | Your Firebase Realtime Database URL. |

---

## Troubleshooting

* **`Firebase HTTP 401` or `403` in the app:** Your Realtime Database rules are blocking unauthenticated reads. In Firebase Console → **Realtime Database → Rules**, set `".read": true` for testing.
* **`Video file not found` in Colab:** Verify `kerala.mp4` exists at `/content/drive/MyDrive/kerala_flood_dataset/kerala.mp4` (or update `input_dir` / `video_path`).
* **`Firebase key not found` in Colab:** Verify `firebase-key.json` is saved directly in `MyDrive` as `/content/drive/MyDrive/firebase-key.json`.
* **App says `"Waiting for frames from Colab..."`:** Confirm `FIREBASE_DB_URL` in the app's **Config** dialog matches `FIREBASE_DB_URL` in Colab with no trailing typos.
