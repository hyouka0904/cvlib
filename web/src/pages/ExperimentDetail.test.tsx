import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

import { AppRoutes } from "../App";

import "../i18n";
import { setLang } from "../i18n";
import i18n from "../i18n";
import { ErrorsCard, metricCharts } from "./ExperimentDetail";

describe("ErrorsCard", () => {
  it("shows one row per error type with its dAP and count", () => {
    setLang("en");
    render(<ErrorsCard errors={{
      ap50: 0.6123, dap: { cls: 0.034, loc: 0.0665, both: 0.0118, dupe: 0.0019, bkg: 0.0396, miss: 0.0753 },
      special: { fp: 0.2, fn: 0.15 }, counts: { cls: 3, loc: 9, both: 1, dupe: 0, bkg: 4, miss: 12, tp: 40 },
    }} />);
    expect(screen.getByText("AP50 61.2")).toBeTruthy();
    const rows = within(screen.getByRole("list", { name: "Where the AP goes" })).getAllByRole("listitem");
    expect(rows).toHaveLength(6);
    expect(within(rows[1]).getByText("+6.65")).toBeTruthy();
    expect(within(rows[5]).getByText("12")).toBeTruthy();
  });
});

describe("metricCharts", () => {
  const t = (k: string) => i18n.t(k);
  it("keeps the plain AP chart for detection runs", () => {
    setLang("en");
    const charts = metricCharts(["AP", "AP50", "APs", "loss", "lr"], false, t);
    expect(charts.map((c) => c.title)).toEqual(["AP", "loss", "lr"]);
  });
  it("labels box and mask AP separately for instance segmentation", () => {
    setLang("en");
    const charts = metricCharts(["AP", "AP50", "mask_AP", "mask_AP50", "mask_APs", "loss_mask"], false, t);
    expect(charts.slice(0, 2)).toEqual([
      { title: "Mask AP (segm)", names: ["mask_AP", "mask_AP50"] },
      { title: "Box AP (bbox)", names: ["AP", "AP50"] },
    ]);
    expect(charts.map((c) => c.title)).not.toContain("mask_APs");
    setLang("zh-TW");
    expect(metricCharts(["AP", "mask_AP"], false, t)[0].title).toBe("Mask AP（遮罩）");
  });
});

describe("report requests follow the job's artifacts", () => {
  const base = { id: 5, name: "run", kind: "train", status: "done", priority: 0, gpus: 0, recipe: "/r.yaml", recipe_id: "r", overrides: [], extra_args: [], work_dir: "/w", sweep_id: null, created_at: 1, started_at: 2, finished_at: 3, pid: null, gpu_ids: [], exit_code: 0, error: "", resume: false, restarts: 0, latest: {}, command: ["cvlib"], task: "detect" };
  const run = async (job: Record<string, unknown>) => {
    const calls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = url.split("?")[0];
      calls.push(path);
      const body = path === "/api/jobs/5" ? job : path === "/api/jobs/5/metrics" ? { names: [], last: 0, points: [] }
        : path === "/api/jobs/5/log" ? { text: "", offset: 0 } : path === "/api/system" ? { scheduler: { gpus: [] }, gpus: [] }
        : path === "/api/jobs/5/files/errors.json" ? { ap50: 0.5, dap: {}, special: { fp: 0, fn: 0 }, counts: {} } : null;
      return body == null ? new Response("{}", { status: 404 }) : new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    }));
    vi.stubGlobal("WebSocket", class { close() {} });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><MemoryRouter initialEntries={["/experiments/5"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
    await screen.findByText("#5 run");
    await waitFor(() => expect(calls).toContain("/api/jobs/5/metrics"));
    return calls;
  };
  it("a detector whose error breakdown was skipped: no errors.json request (no 404)", async () => {
    setLang("en");
    const calls = await run({ ...base, artifacts: [] });
    expect(calls.some((c) => c.includes("errors.json") || c.endsWith("/classification"))).toBe(false);
  });
  it("a detector with errors.json shows the breakdown", async () => {
    setLang("en");
    const calls = await run({ ...base, artifacts: ["errors.json"] });
    await waitFor(() => expect(calls).toContain("/api/jobs/5/files/errors.json"));
    expect(calls.some((c) => c.endsWith("/classification"))).toBe(false);
  });
});

describe("predicted pictures", () => {
  const show = (command: string[], pictures: string[]) => {
    const job = { id: 7, name: "v", kind: "predict", status: "done", priority: 0, gpus: 0, recipe: "/r.yaml", recipe_id: "r", overrides: [], extra_args: [], work_dir: "/w", sweep_id: null, created_at: 1, started_at: 2, finished_at: 3, pid: null, gpu_ids: [], exit_code: 0, error: "", resume: false, restarts: 0, latest: {}, command, task: "detect" };
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = url.split("?")[0];
      const body = path === "/api/jobs/7" ? job : path === "/api/jobs/7/metrics" ? { names: [], last: 0, points: [] } : path === "/api/jobs/7/log" ? { text: "", offset: 0 } : path.startsWith("/api/jobs/7/pictures/") ? { pictures } : null;
      return body == null ? new Response("{}", { status: 404 }) : new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    }));
    vi.stubGlobal("WebSocket", class { close() {} });
    setLang("en");
    return render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={["/experiments/7"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
  };
  it("of a folder are shown one by one, and more on request", async () => {
    show(["cvlib", "predict", "--output", "/w/output", "--save", "/w/detections.json"], Array.from({ length: 30 }, (_, i) => `output/a #${i}.jpg`));
    expect((await screen.findByAltText("a #0.jpg")).getAttribute("src")).toBe("/api/jobs/7/files/output/a%20%230.jpg");
    expect(screen.getByRole("link", { name: "a #0.jpg" }).getAttribute("href")).toBe("/api/jobs/7/files/output/a%20%230.jpg");
    expect(screen.queryByRole("link", { name: "Download" })).toBeNull(); // a folder is no file
    expect(screen.getByRole("link", { name: "Detections (JSON)" })).toBeTruthy();
    expect(screen.queryByAltText("a #29.jpg")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    expect(screen.getByAltText("a #29.jpg")).toBeTruthy();
    vi.unstubAllGlobals();
  });
  it("of one file are that file", async () => {
    show(["cvlib", "predict", "--output", "/w/output.png"], ["output.png"]);
    expect((await screen.findByAltText("output.png")).getAttribute("src")).toBe("/api/jobs/7/files/output.png");
    expect(screen.getByRole("link", { name: "Download" }).getAttribute("href")).toBe("/api/jobs/7/files/output.png");
    vi.unstubAllGlobals();
  });
});

describe("a predicted video", () => {
  it("comes as pictures when the browser cannot decode it", async () => {
    const job = { id: 7, name: "v", kind: "predict", status: "done", priority: 0, gpus: 0, recipe: "/r.yaml", recipe_id: "r", overrides: [], extra_args: [], work_dir: "/w", sweep_id: null, created_at: 1, started_at: 2, finished_at: 3, pid: null, gpu_ids: [], exit_code: 0, error: "", resume: false, restarts: 0, latest: {}, command: ["cvlib", "predict", "--output", "/w/output.mp4"], task: "detect" };
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = url.split("?")[0];
      const body = path === "/api/jobs/7" ? job : path === "/api/jobs/7/metrics" ? { names: [], last: 0, points: [] } : path === "/api/jobs/7/log" ? { text: "", offset: 0 } : null;
      return body == null ? new Response("{}", { status: 404 }) : new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    }));
    vi.stubGlobal("WebSocket", class { close() {} });
    setLang("en");
    const { container } = render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={["/experiments/7"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
    await waitFor(() => expect(container.querySelector("video")).toBeTruthy());
    fireEvent.error(container.querySelector("video")!);
    expect((await screen.findByAltText("output.mp4")).getAttribute("src")).toBe("/api/jobs/7/play/output.mp4?n=1");
    fireEvent.click(screen.getByRole("button", { name: "Play again" }));
    expect(screen.getByAltText("output.mp4").getAttribute("src")).toContain("?n=2");
    vi.unstubAllGlobals();
  });
});
