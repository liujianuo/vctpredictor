import type { NextConfig } from "next";

/**
 * Next.js configuration for the static-export frontend (roadmap P8).
 *
 * - `output: "export"`: there is no application server (decision C in
 *   presentation_roadmap.md); `next build` emits a fully static site into
 *   `out/` that any static host (e.g. Vercel's static tier) can serve.
 *   A consequence is that every page must be statically generatable at
 *   build time — dynamic request-time behaviour (API routes, route
 *   handlers, middleware) is unavailable.
 * - `images.unoptimized`: Next's Image Optimization API needs a server;
 *   a static export has none, so `next/image` must serve images as-is.
 *   We do not use remote images in this milestone, but the flag keeps the
 *   export build from failing if a later milestone introduces one.
 * - `trailingSlash: true`: every route resolves as a directory path
 *   (`/fixtures/1/` rather than `/fixtures/1`). Chosen so that relative
 *   asset/JSON references under a route resolve identically on Vercel's
 *   static hosting and on a plain file server, and so the committed
 *   bundled artifact at `/data/predictions.json` is reachable at a stable
 *   URL regardless of the enclosing route.
 */
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
  trailingSlash: true,
};

export default nextConfig;
