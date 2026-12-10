import type { NextConfig } from "next";

// The FastAPI backend (repo root) holds every API key. The browser only ever talks to
// this origin; /api/* is proxied server-side, so there is no CORS and no key exposure.
const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
// Free-tier providers can throttle a request to ~40 s; the default 30 s proxy timeout would turn that into a bare 500.
const PROXY_TIMEOUT_MS = 120_000;

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  experimental: { proxyTimeout: PROXY_TIMEOUT_MS },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND_URL}/api/:path*` }];
  },
};

export default nextConfig;
