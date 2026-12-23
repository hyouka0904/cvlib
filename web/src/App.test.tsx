import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import "./i18n";
import { setLang } from "./i18n";
import { AppRoutes } from "./App";

const responses: Record<string, unknown> = {
  "/api/jobs": { jobs: [{ id: 7, name: "yolox run", kind: "train", status: "running", priority: 0, gpus: 1, recipe: "/x.yaml", recipe_id: "builtin/recipes/x.yaml", overrides: [], extra_args: [], work_dir: "/w", sweep_id: null, created_at: 1, started_at: 2, finished_at: null, pid: 1, gpu_ids: [0], exit_code: null, error: "", resume: false, restarts: 0, latest: { epoch: 3, progress: 0.5 } }], next: null },
  "/api/leaderboard": [{ name: "D-FINE-S", family: "detr", recipe: "dfine_s_coco", recipe_id: "builtin/recipes/dfine_s_coco.yaml", weights: "dfine_s", task: "detect", metric: "AP", metric_label: "box AP", set: "COCO val2017", images: 5000, note: null, trial: null, published: 48.5, input: 640, source: "paper", params: 10e6, gflops: 25.7, speed: null, measured: null, verified: false }],
  "/api/system": { version: "0.1", python: "3.12", torch: "2", platform: "linux", cpu_count: 4, cvlib_home: "/h", cuda: null, gpus: [], disk: { total: 100, free: 50 }, scheduler: { running: true, gpus: [], reserved: [], max_cpu_jobs: 1 } },
  "/api/annotate/projects": [{ id: 1, name: "traffic", task: "detect", labels: [{ id: 1, name: "car", color: "#4fd1c5", attributes: [] }], tags: [], created_at: 1, items: 12, datasets: [{ id: 3, project_id: 1, name: "day", created_at: 1 }] }],
  "/api/graph/validate": { name: "new_model", task: "detect", valid: true, issues: [], nodes: [], outputs: [], groups: {}, scales: [], scale: null, layout: {} },
  "/api/components": [{ name: "Focus", category: "backbone", ports_in: 1, ports_out: 1, uses_targets: false, doc: "", args_schema: {}, scaled: {} }],
};

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const path = url.split("?")[0];
    return new Response(JSON.stringify(responses[path] ?? []), { headers: { "content-type": "application/json" } });
  }));
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("overview", () => {
  it("shows the leaderboard and the running job in English", async () => {
    setLang("en");
    renderAt("/");
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeInTheDocument();
    expect((await screen.findAllByText("D-FINE-S")).length).toBeGreaterThan(0);
    expect(await screen.findByText("yolox run")).toBeInTheDocument();
    expect(await screen.findByText("epoch 3")).toBeInTheDocument();
    expect(await screen.findByText("1 running · 0 queued")).toBeInTheDocument();
  });
  it("switches to Traditional Chinese", async () => {
    setLang("zh-TW");
    renderAt("/");
    expect(await screen.findByRole("heading", { name: "總覽" })).toBeInTheDocument();
    expect(await screen.findByText("待驗證")).toBeInTheDocument();
    setLang("en");
  });
});

describe("inference", () => {
  it("switches to video mode", async () => {
    setLang("en");
    renderAt("/inference");
    fireEvent.click(await screen.findByRole("radio", { name: "Video" }));
    expect(screen.getByRole("button", { name: "Open video" })).toBeInTheDocument();
    expect(screen.getByText("Drop a video or click to choose")).toBeInTheDocument();
  });
});

describe("data", () => {
  it("lists projects with their labels and datasets", async () => {
    setLang("en");
    renderAt("/data");
    expect(await screen.findByText("traffic")).toBeInTheDocument();
    expect(screen.getByText("12 images")).toBeInTheDocument();
    expect(screen.getByText("car")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /day/ })).toHaveAttribute("href", "/data/3");
  });
});

describe("component editor", () => {
  it("starts an empty graph and adds a component from the palette", async () => {
    setLang("en");
    renderAt("/editor");
    expect(await screen.findByText("Unsaved new graph")).toBeInTheDocument();
    expect(screen.getByText(/add components from the palette/)).toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: /Focus/ }));
    expect(await screen.findByRole("textbox", { name: "ID" })).toHaveValue("focus");
  });
});
