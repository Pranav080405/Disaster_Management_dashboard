/**
 * Cloudflare Worker — Quick Tunnel Pointer + Permanent Web Dashboard
 *
 * Setup:
 * 1. Create a Cloudflare Workers KV namespace (e.g. "DISASTER_TUNNEL_KV").
 * 2. In your Worker settings (Settings -> Variables -> KV Namespace Bindings),
 *    bind that namespace to the variable name:
 *      DISASTER_KV
 * 3. Deploy this script as your Worker:
 *    - GET /           -> Returns {"tunnel_url", "status", "updated_at"} JSON (for Android APK & Web)
 *    - GET /dashboard  -> Serves the live Web + Leaflet.js dashboard (works on any browser)
 *
 * Note: Only the active trycloudflare.com URL and stream status are stored in KV.
 * Annotated frames never touch Cloudflare KV — the browser fetches them directly from Colab.
 */

const OFFLINE_RESPONSE = {
  tunnel_url: "",
  status: "offline",
};

const WEB_DASHBOARD_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Disaster Management — Live Web Dashboard</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
  <style>
    :root {
      --bg: #0d1117; --hdr: #161b22; --badge: #21262d; --border: #30363d;
      --text: #e6edf3; --muted: #8b949e; --green: #2ea043; --red: #f85149; --blue: #58a6ff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      height: 100vh; display: flex; flex-direction: column; overflow: hidden;
    }
    header {
      background: var(--hdr); border-bottom: 1px solid var(--border);
      padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .title { font-size: 17px; font-weight: 600; }
    .sub { font-size: 12px; color: var(--muted); }
    .hdr-right { display: flex; align-items: center; gap: 8px; }
    .pill {
      padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;
      background: var(--badge); border: 1px solid var(--border);
    }
    .pill.alert { background: #3b1d1e; border-color: var(--red); color: #ffb4ae; }
    button {
      background: var(--badge); color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 6px 12px; font-size: 12px; cursor: pointer; font-weight: 600;
    }
    button:hover:not(:disabled) { border-color: var(--blue); }
    button:disabled { opacity: 0.45; cursor: default; }
    button.live-on { background: var(--green); border-color: var(--green); }
    main {
      flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 360px; gap: 12px; padding: 12px;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; grid-template-rows: 1fr 220px; }
    }
    .viewer {
      background: #010409; border: 1px solid var(--border); border-radius: 10px;
      position: relative; overflow: hidden; display: flex; align-items: center; justify-content: center;
      user-select: none; touch-action: none;
    }
    .viewer img {
      max-width: 100%; max-height: 100%; object-fit: contain; transform-origin: center center;
      transition: transform 0.05s linear;
    }
    .placeholder { color: var(--muted); font-size: 14px; text-align: center; padding: 24px; }
    .side {
      background: var(--hdr); border: 1px solid var(--border); border-radius: 10px;
      display: flex; flex-direction: column; min-height: 0; overflow: hidden;
    }
    .tabs {
      display: flex; align-items: center; justify-content: space-between;
      padding: 8px 10px; background: #12171e; border-bottom: 1px solid var(--border); gap: 6px;
    }
    .tab-group { display: flex; gap: 6px; }
    .tab-btn { padding: 4px 10px; font-size: 12px; background: var(--badge); }
    .tab-btn.active { background: #1f2d3d; border-color: var(--blue); }
    .gps-badge { font-size: 11px; color: var(--muted); }
    .gps-badge.ready { color: var(--green); }
    .tab-body { flex: 1; min-height: 0; overflow-y: auto; padding: 10px; background: #0b0f14; }
    .kv-row {
      display: flex; justify-content: space-between; gap: 10px; padding: 4px 0;
      border-bottom: 1px solid #161b22; font-size: 12px;
    }
    .kv-k { color: var(--muted); }
    .kv-v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; text-align: right; word-break: break-all; }
    .map-wrap { position: relative; width: 100%; height: 100%; min-height: 170px; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }
    #leaflet-map { width: 100%; height: 100%; background: #070a0e; }
    .leaflet-tile-pane { filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%); }
    .map-overlay {
      position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
      pointer-events: none; z-index: 500; text-align: center; padding: 12px;
      background: rgba(13, 17, 23, 0.55); color: var(--muted); font-size: 12px;
    }
    footer {
      background: var(--hdr); border-top: 1px solid var(--border);
      padding: 10px 16px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    }
    .caption { font-size: 13px; }
    .controls { display: flex; align-items: center; gap: 8px; }
    dialog {
      background: var(--hdr); color: var(--text); border: 1px solid var(--border);
      border-radius: 10px; padding: 18px; width: min(420px, 92vw);
    }
    dialog::backdrop { background: rgba(0, 0, 0, 0.65); }
    label { display: block; font-size: 11px; color: var(--muted); margin-top: 10px; margin-bottom: 4px; }
    input {
      width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--bg); color: var(--text); font-size: 13px;
    }
    .dlg-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
    .btn-primary { background: var(--blue); color: #000; border-color: var(--blue); }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">Disaster Management</div>
      <div class="sub" id="run-sub">No active run • waiting</div>
    </div>
    <div class="hdr-right">
      <div class="pill" id="det-pill">det: 0</div>
      <button id="btn-config">Config</button>
    </div>
  </header>

  <main>
    <div class="viewer" id="viewer">
      <div class="placeholder" id="viewer-msg">Click Config to enter API_SECRET (and Worker URL if needed)...</div>
      <img id="frame-img" alt="Live drone frame" style="display:none" />
    </div>

    <aside class="side">
      <div class="tabs">
        <div class="tab-group">
          <button class="tab-btn active" id="tab-meta-btn">Metadata</button>
          <button class="tab-btn" id="tab-map-btn">Map (Leaflet)</button>
        </div>
        <span class="gps-badge" id="gps-badge">GPS: None</span>
      </div>
      <div class="tab-body" id="tab-meta"></div>
      <div class="tab-body" id="tab-map" style="display:none; padding: 8px;">
        <div class="map-wrap">
          <div id="leaflet-map"></div>
          <div class="map-overlay" id="map-overlay">
            Leaflet.js ready — awaiting GPS in frame.metadata.gps (EXIF / XMP / MAVLink)
          </div>
        </div>
      </div>
    </aside>
  </main>

  <footer>
    <div class="caption" id="caption">Processed: 0 | Total detections: 0</div>
    <div class="controls">
      <button id="btn-prev" disabled>Prev</button>
      <button id="btn-next" disabled>Next</button>
      <button id="btn-live" class="live-on">LIVE</button>
    </div>
  </footer>

  <dialog id="cfg-dialog">
    <h3 style="margin:0 0 6px 0; font-size:16px;">Stream Configuration</h3>
    <div style="font-size:12px; color:var(--muted);">
      Enter your shared <code>API_SECRET</code>. Leave Worker Pointer URL blank when opening a Quick Tunnel URL directly.
    </div>
    <label for="inp-pointer">WORKER_POINTER_URL (optional on direct tunnel)</label>
    <input id="inp-pointer" placeholder="https://disaster-pointer.your-name.workers.dev" />
    <label for="inp-secret">API_SECRET</label>
    <input id="inp-secret" type="password" placeholder="Bearer token matching Colab" />
    <div class="dlg-actions">
      <button id="btn-cancel">Cancel</button>
      <button class="btn-primary" id="btn-save">Save</button>
    </div>
  </dialog>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <script>
    const isWorkerMode = location.pathname.startsWith("/dashboard");
    const defaultPointer = isWorkerMode ? location.origin : "";
    let pointerUrl = (localStorage.getItem("dm_pointer_url") ?? defaultPointer).replace(/\\/+$/, "");
    let apiSecret = localStorage.getItem("dm_api_secret") || "";
    let activeTunnelUrl = isWorkerMode ? "" : location.origin;

    let frames = [];
    let runName = "";
    let statusText = "waiting";
    let processedCount = 0;
    let totalDetections = 0;
    let selectedIndex = 0;
    let autoLive = true;

    let scale = 1, panX = 0, panY = 0, dragging = false, lastX = 0, lastY = 0;
    let leafletMap = null, flightLine = null, droneMarker = null, centeredOnce = false;

    const elSub = document.getElementById("run-sub");
    const elDet = document.getElementById("det-pill");
    const elImg = document.getElementById("frame-img");
    const elMsg = document.getElementById("viewer-msg");
    const elCap = document.getElementById("caption");
    const elMeta = document.getElementById("tab-meta");
    const elGpsBadge = document.getElementById("gps-badge");
    const elMapOverlay = document.getElementById("map-overlay");
    const elPrev = document.getElementById("btn-prev");
    const elNext = document.getElementById("btn-next");
    const elLive = document.getElementById("btn-live");
    const dlg = document.getElementById("cfg-dialog");

    function applyTransform() {
      elImg.style.transform = \`translate(\${panX}px, \${panY}px) scale(\${scale})\`;
    }
    function resetZoom() { scale = 1; panX = 0; panY = 0; applyTransform(); }

    const viewer = document.getElementById("viewer");
    viewer.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      scale = Math.min(5, Math.max(1, scale * factor));
      if (scale === 1) { panX = 0; panY = 0; }
      applyTransform();
    }, { passive: false });
    viewer.addEventListener("dblclick", resetZoom);
    viewer.addEventListener("mousedown", (e) => {
      if (scale <= 1) return;
      dragging = true; lastX = e.clientX; lastY = e.clientY;
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      panX += e.clientX - lastX; panY += e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      applyTransform();
    });
    window.addEventListener("mouseup", () => { dragging = false; });

    function ensureMap() {
      if (leafletMap || typeof L === "undefined") return;
      leafletMap = L.map("leaflet-map", { zoomControl: true }).setView([10.8505, 76.2711], 7);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "© OpenStreetMap"
      }).addTo(leafletMap);
      flightLine = L.polyline([], { color: "#58a6ff", weight: 3 }).addTo(leafletMap);
      droneMarker = L.circleMarker([10.8505, 76.2711], {
        radius: 7, color: "#2ea043", fillColor: "#2ea043", fillOpacity: 0.9
      });
    }

    document.getElementById("tab-meta-btn").onclick = () => {
      document.getElementById("tab-meta-btn").classList.add("active");
      document.getElementById("tab-map-btn").classList.remove("active");
      document.getElementById("tab-meta").style.display = "block";
      document.getElementById("tab-map").style.display = "none";
    };
    document.getElementById("tab-map-btn").onclick = () => {
      document.getElementById("tab-map-btn").classList.add("active");
      document.getElementById("tab-meta-btn").classList.remove("active");
      document.getElementById("tab-meta").style.display = "none";
      document.getElementById("tab-map").style.display = "block";
      ensureMap();
      if (leafletMap) setTimeout(() => { leafletMap.invalidateSize(); updateMap(); }, 50);
    };

    function addKvRow(container, key, val) {
      const row = document.createElement("div");
      row.className = "kv-row";
      const k = document.createElement("span"); k.className = "kv-k"; k.textContent = key;
      const v = document.createElement("span"); v.className = "kv-v"; v.textContent = val;
      row.append(k, v);
      container.appendChild(row);
    }

    function updateMap() {
      if (!leafletMap) return;
      const gpsPts = [];
      for (let i = 0; i < frames.length; i++) {
        const g = frames[i].metadata?.gps;
        if (g && g.available && g.latitude != null && g.longitude != null) {
          gpsPts.push({ idx: i, lat: g.latitude, lon: g.longitude, frame: frames[i] });
        }
      }
      if (gpsPts.length === 0) {
        elMapOverlay.style.display = "flex";
        flightLine.setLatLngs([]);
        if (leafletMap.hasLayer(droneMarker)) leafletMap.removeLayer(droneMarker);
        return;
      }
      elMapOverlay.style.display = "none";
      flightLine.setLatLngs(gpsPts.map((p) => [p.lat, p.lon]));
      const active = gpsPts.find((p) => p.idx === selectedIndex) || gpsPts[gpsPts.length - 1];
      const color = active.frame.detections > 0 ? "#f85149" : "#2ea043";
      droneMarker.setLatLng([active.lat, active.lon]).setStyle({ color, fillColor: color });
      if (!leafletMap.hasLayer(droneMarker)) droneMarker.addTo(leafletMap);
      droneMarker.bindPopup(\`\${active.frame.frame_name || active.frame.frame} • det: \${active.frame.detections}\`);
      if (!centeredOnce) {
        leafletMap.setView([active.lat, active.lon], 16);
        centeredOnce = true;
      }
    }

    function render(errorMsg = null) {
      elSub.textContent = \`\${runName || "No active run"} • \${statusText}\`;
      const f = frames[selectedIndex] || null;
      const det = f ? f.detections : 0;
      elDet.textContent = \`det: \${det}\`;
      elDet.className = det > 0 ? "pill alert" : "pill";

      if (f && f.image_b64) {
        const src = \`data:image/jpeg;base64,\${f.image_b64}\`;
        if (elImg.getAttribute("data-frame") !== String(f.frame)) {
          elImg.setAttribute("data-frame", String(f.frame));
          elImg.src = src;
          resetZoom();
        }
        elImg.style.display = "block";
        elMsg.style.display = "none";
        const fname = f.frame_name || \`frame_\${String(f.frame).padStart(4, "0")}.jpg\`;
        elCap.textContent = \`\${fname}  |  \${selectedIndex + 1} / \${frames.length}  |  max_conf: \${(f.max_conf ?? 0).toFixed(2)}\`;
      } else {
        elImg.style.display = "none";
        elMsg.style.display = "block";
        elMsg.textContent = errorMsg || "Waiting for frames from Colab...";
        elCap.textContent = \`Processed: \${processedCount}  |  Total detections: \${totalDetections}\`;
      }

      elPrev.disabled = !(frames.length > 0 && selectedIndex > 0);
      elNext.disabled = !(frames.length > 0 && selectedIndex < frames.length - 1);
      elLive.textContent = autoLive ? "LIVE" : "PAUSED";
      elLive.className = autoLive ? "live-on" : "";

      elMeta.innerHTML = "";
      if (!f) {
        const empty = document.createElement("div");
        empty.className = "placeholder";
        empty.textContent = "Waiting for frame metadata...";
        elMeta.appendChild(empty);
        elGpsBadge.textContent = "GPS: None";
        elGpsBadge.className = "gps-badge";
      } else {
        addKvRow(elMeta, "frame", f.frame_name || String(f.frame));
        if (f.timestamp) addKvRow(elMeta, "timestamp", f.timestamp);
        addKvRow(elMeta, "detections", \`\${f.detections} (max_conf=\${(f.max_conf ?? 0).toFixed(2)})\`);
        const meta = f.metadata || {};
        for (const [k, v] of Object.entries(meta)) {
          if (k === "gps" || v === null || v === undefined) continue;
          if (k === "jpeg_bytes") {
            addKvRow(elMeta, "jpeg_size", \`\${(Number(v) / 1024).toFixed(1)} KB (\${v} B)\`);
          } else {
            addKvRow(elMeta, k, String(v));
          }
        }
        const g = meta.gps;
        if (g && g.available && g.latitude != null && g.longitude != null) {
          elGpsBadge.textContent = "GPS: Ready";
          elGpsBadge.className = "gps-badge ready";
          addKvRow(elMeta, "gps", \`\${g.latitude.toFixed(6)}, \${g.longitude.toFixed(6)}\`);
        } else {
          elGpsBadge.textContent = "GPS: None";
          elGpsBadge.className = "gps-badge";
          addKvRow(elMeta, "gps", \`Unavailable (\${g?.source || "video_stream"})\`);
        }
      }
      updateMap();
    }

    elPrev.onclick = () => {
      if (selectedIndex > 0) { autoLive = false; selectedIndex--; render(); }
    };
    elNext.onclick = () => {
      if (selectedIndex < frames.length - 1) {
        selectedIndex++;
        if (selectedIndex === frames.length - 1) autoLive = true;
        render();
      }
    };
    elLive.onclick = () => { autoLive = !autoLive; render(); };

    setInterval(() => {
      if (autoLive && frames.length > 0 && selectedIndex < frames.length - 1) {
        selectedIndex++;
        render();
      }
    }, 3000);

    document.getElementById("btn-config").onclick = () => {
      document.getElementById("inp-pointer").value = pointerUrl;
      document.getElementById("inp-secret").value = apiSecret;
      dlg.showModal();
    };
    document.getElementById("btn-cancel").onclick = () => dlg.close();
    document.getElementById("btn-save").onclick = () => {
      pointerUrl = document.getElementById("inp-pointer").value.trim().replace(/\\/+$/, "");
      apiSecret = document.getElementById("inp-secret").value.trim();
      localStorage.setItem("dm_pointer_url", pointerUrl);
      localStorage.setItem("dm_api_secret", apiSecret);
      if (pointerUrl) activeTunnelUrl = "";
      else if (!isWorkerMode) activeTunnelUrl = location.origin;
      dlg.close();
      render();
    };

    async function pollLoop() {
      while (true) {
        if (!apiSecret) {
          render("Click Config to enter API_SECRET...");
          await new Promise((r) => setTimeout(r, 1500));
          continue;
        }
        try {
          if (!activeTunnelUrl) {
            const pUrl = pointerUrl || (isWorkerMode ? location.origin : "");
            if (!pUrl) {
              render("Enter WORKER_POINTER_URL in Config or open from Colab tunnel.");
              await new Promise((r) => setTimeout(r, 2000));
              continue;
            }
            const pResp = await fetch(pUrl, { cache: "no-store" });
            if (!pResp.ok) throw new Error(\`Worker HTTP \${pResp.status}\`);
            const pJson = await pResp.json();
            statusText = pJson.status || "offline";
            if (!pJson.tunnel_url) {
              render(\`Stream is \${statusText} — waiting for Colab tunnel...\`);
              await new Promise((r) => setTimeout(r, 2500));
              continue;
            }
            activeTunnelUrl = pJson.tunnel_url.replace(/\\/+$/, "");
          }

          const since = frames.length > 0 ? frames[frames.length - 1].frame : 0;
          const resp = await fetch(\`\${activeTunnelUrl}/api/latest?since=\${since}\`, {
            headers: { Authorization: \`Bearer \${apiSecret}\` },
            cache: "no-store"
          });
          if (resp.status === 401 || resp.status === 403) {
            statusText = "unauthorized";
            render(\`Unauthorized (HTTP \${resp.status}) — check API_SECRET in Config\`);
            await new Promise((r) => setTimeout(r, 2000));
            continue;
          }
          if (!resp.ok) throw new Error(\`Tunnel HTTP \${resp.status}\`);
          const data = await resp.json();

          if (data.run_name && runName && data.run_name !== runName) {
            runName = data.run_name;
            frames = [];
            selectedIndex = 0;
            centeredOnce = false;
            continue;
          }

          runName = data.run_name || runName;
          statusText = data.status || "running";
          processedCount = data.processed || 0;
          totalDetections = data.total_detections || 0;

          const seen = new Set(frames.map((x) => x.frame));
          for (const item of (data.frames || [])) {
            if (item.frame > since && !seen.has(item.frame)) {
              frames.push(item);
              seen.add(item.frame);
            }
          }
          render(null);
        } catch (err) {
          if (pointerUrl || isWorkerMode) activeTunnelUrl = "";
          render(\`Reconnecting (\${err.message})...\`);
        }
        await new Promise((r) => setTimeout(r, 1500));
      }
    }

    if (!apiSecret) {
      document.getElementById("inp-pointer").value = pointerUrl;
      dlg.showModal();
    }
    render();
    pollLoop();
  </script>
</body>
</html>`;

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "Access-Control-Allow-Origin": "*",
    },
  });
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type",
        },
      });
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Method not allowed" }, 405);
    }

    const url = new URL(request.url);
    if (url.pathname === "/dashboard" || url.pathname === "/dashboard/") {
      return new Response(WEB_DASHBOARD_HTML, {
        status: 200,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
        },
      });
    }

    if (!env || !env.DISASTER_KV) {
      return jsonResponse({ ...OFFLINE_RESPONSE, error: "DISASTER_KV binding missing" }, 500);
    }

    const raw = await env.DISASTER_KV.get("latest_tunnel_url", { cacheTtl: 30 });
    if (!raw) {
      return jsonResponse(OFFLINE_RESPONSE);
    }

    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed.tunnel_url !== "string") {
        return jsonResponse(OFFLINE_RESPONSE);
      }
      return jsonResponse(parsed);
    } catch {
      return jsonResponse(OFFLINE_RESPONSE);
    }
  },
};
