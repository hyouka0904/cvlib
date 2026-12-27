import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// `npm run dev` passes the API on to a running `cvlib serve` (CVLIB_SERVER: another address; CVLIB_TOKEN: its key, from
// ~/.cvlib/server_token); `npm run build` writes into the Python package. VITE_API_BASE: see src/lib/http.ts.
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../cvlib/server/static", emptyOutDir: true, chunkSizeWarningLimit: 1500 },
  server: {
    proxy: { "/api": { target: env.CVLIB_SERVER || "http://127.0.0.1:8765", ws: true, headers: env.CVLIB_TOKEN ? { authorization: `Bearer ${env.CVLIB_TOKEN}` } : undefined } },
  },
  test: { environment: "jsdom", testTimeout: 20_000, globals: true, setupFiles: ["./src/test-setup.ts"], include: ["src/**/*.test.{ts,tsx}"] },
});
