# Disaster Management Dashboard (Android + Colab Firebase Push)

An Android viewer APK built automatically via GitHub Actions that receives live YOLO11n human-detection frames pushed from Google Colab through Firebase.

## 1. Download the APK from GitHub
1. Open the **Actions** tab in this GitHub repository.
2. Click the latest **Build Android APK** workflow run.
3. Download the **`disaster-management-apk`** artifact (`.zip` containing `app-debug.apk`).
4. Install `app-debug.apk` on your Android phone.

## 2. Firebase Setup (One-Time)
1. Create a project at [Firebase Console](https://console.firebase.google.com).
2. Enable **Realtime Database** (start in test mode for quick testing, or restrict writes to your Service Account and allow reads).
3. Enable **Storage**.
4. Go to **Project Settings → Service Accounts → Generate new private key**, save it as `firebase-key.json` in your Google Drive (`/content/drive/MyDrive/firebase-key.json`).

## 3. Run in Google Colab
1. Use `colab/disaster_colab_firebase.py`.
2. Update `FIREBASE_DB_URL` and `FIREBASE_BUCKET` with your Firebase project values.
3. Run the Colab cell.
4. Open the Android app, tap **Config**, and paste your `FIREBASE_DB_URL`. Frames will appear live as Colab processes them.
