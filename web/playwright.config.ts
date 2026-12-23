import { defineConfig } from "@playwright/test";

// Browser tests against a real server, scheduler and small models on a CPU (scripts/e2e_home.py).
// Build the GUI first (npm run build), then: npm run e2e
const port = Number(process.env.E2E_PORT ?? 8790);
const python = process.env.E2E_PYTHON ?? (process.platform === "win32" ? "..\\.venv\\Scripts\\python.exe" : "../.venv/bin/python");
const home = process.env.E2E_HOME ?? "e2e-home";

export default defineConfig({
  testDir: "e2e",
  workers: 1, // the tests are one story: a model trained in one is used in the next
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  timeout: 240_000,
  expect: { timeout: 15_000 },
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    viewport: { width: 1500, height: 900 },
    actionTimeout: 15_000,
    navigationTimeout: 30_000,
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: {
    command: `${python} ../scripts/e2e_home.py ${home} --port ${port}`,
    url: `http://127.0.0.1:${port}/api/system`,
    timeout: 600_000,
    stdout: "pipe",
    stderr: "pipe",
    gracefulShutdown: { signal: "SIGTERM", timeout: 10_000 },
  },
});
