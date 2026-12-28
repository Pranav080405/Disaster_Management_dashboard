/**
 * Cloudflare Worker: Disaster Management Tunnel Pointer
 *
 * Setup:
 * 1. Create a Cloudflare Worker in the Cloudflare Dashboard (or via Wrangler).
 * 2. Bind your Workers KV Namespace (c9778601aaa0482da2535d3ad2f0284d) to this Worker
 *    with the variable/binding name: DISASTER_KV
 * 3. Deploy this script. Its *.workers.dev URL is your permanent WORKER_POINTER_URL
 *    for the Android app.
 */

export default {
  async fetch(request, env) {
    const raw = await env.DISASTER_KV.get("latest_tunnel_url", { cacheTtl: 30 });

    const body = raw
      ? raw
      : JSON.stringify({
          tunnel_url: "",
          status: "offline",
        });

    return new Response(body, {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    });
  },
};
