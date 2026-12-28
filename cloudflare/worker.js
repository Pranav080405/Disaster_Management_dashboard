/**
 * Cloudflare Worker — Ephemeral Quick Tunnel Pointer
 *
 * Setup:
 * 1. Create a Cloudflare Workers KV namespace (e.g. "DISASTER_TUNNEL_KV").
 * 2. In your Worker settings (Settings -> Variables -> KV Namespace Bindings),
 *    bind that namespace to the variable name:
 *      DISASTER_KV
 * 3. Deploy this script as your Worker and copy its *.workers.dev URL into
 *    the Android app's Config dialog (WORKER_POINTER_URL).
 *
 * Note: Only the active trycloudflare.com URL and stream status are stored in KV.
 * No annotated frames or detection payloads ever touch Cloudflare KV.
 */

const OFFLINE_RESPONSE = {
  tunnel_url: "",
  status: "offline",
};

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

export default {
  async fetch(request, env) {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Method not allowed" }, 405);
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
