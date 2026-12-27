import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import contract from "../contract.json";
import "../i18n";
import { setLang } from "../i18n";
import { AppRoutes } from "../App";
import { useLive } from "../lib/live";

const job = { id: 9, name: "prelabel dataset 3", kind: "prelabel", status: "running", priority: 0, gpus: 0, recipe: "/x.yaml", recipe_id: "x", overrides: [], extra_args: ["--dataset", "3", "--conf", "0.3"], work_dir: "/w", sweep_id: null, created_at: 1, started_at: 2, finished_at: null, pid: 1, gpu_ids: [], exit_code: null, error: "", resume: false, restarts: 0, latest: { progress: 0.5 } };
const dataset = { id: 3, project_id: 1, name: "day", created_at: 1, project: { id: 1, name: "traffic", task: "detect", labels: [], tags: [], created_at: 1 }, status_counts: { unlabeled: 1, in_progress: 0, done: 0, reviewed: 0 }, items: 1, pending: 0, errors: 0, snapshots: [] };
const calls: string[] = [];

beforeEach(() => {
  calls.length = 0;
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const path = url.split("?")[0];
    calls.push(path);
    const body = path === "/api/jobs" ? { jobs: [job], next: null }
      : path === "/api/annotate/options" ? contract.project_options
      : path === "/api/annotate/datasets/3" ? dataset
      : path === "/api/annotate/datasets/3/items" ? { items: [], next: null }
      : path === "/api/annotate/datasets/3/stats" ? { labels: [], tags: [], boxes: 0, sizes: { small: 0, medium: 0, large: 0 }, size_hist: [], imbalance: null, status_counts: dataset.status_counts }
      : path === "/api/annotate/datasets/3/checks" ? { totals: {}, issues: [], truncated: false }
      : path === "/api/system" ? { scheduler: { gpus: [] }, gpus: [] }
      : [];
    return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
  }));
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});

describe("dataset page", () => {
  it("reloads the dataset when a prelabel job finishes while it is open", async () => {
    setLang("en");
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><MemoryRouter initialEntries={["/data/3"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
    expect(await screen.findByText("#9 prelabel dataset 3")).toBeInTheDocument();
    const before = calls.filter((c) => c === "/api/annotate/datasets/3").length;
    act(() => useLive.setState({ jobs: { 9: { ...job, status: "done" } as never } }));
    await waitFor(() => expect(calls.filter((c) => c === "/api/annotate/datasets/3").length).toBeGreaterThan(before));
    useLive.setState({ jobs: {} });
  });
});
