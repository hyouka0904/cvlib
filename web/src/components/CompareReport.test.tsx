import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { AppRoutes } from "../App";
import { setLang } from "../i18n";

const row = {
  id: 3, label: "mine", kind: "eval", recipe: "r", status: "done", task: "detect", metric: "AP", score: "41.2", paper_score: "", group: "A", best: false, trial: false, external: false,
  epoch: null, gflops: 26.8, size_text: "9.0M", speed_text: "3.2", data: "val", images: 50, input: "640", training: "epochs: 3", hardware: "cpu", source: "cvlib job #3", note: null,
  errors: { cls: 0.125, loc: 0, both: 0, dupe: 0, bkg: 0, miss: 0 },
};
const paper = { ...row, id: null, label: "YOLOX-S", kind: "paper", recipe: "yolox_s_coco", score: "40.5", group: "B", errors: null, source: "published: zoo", training: null, speed_text: "" };
const checks = [
  { key: "metric", title: "Metric", level: "ok", text: "the same for all", groups: [] },
  { key: "data", title: "Evaluation data", level: "bad", text: "different data", groups: [{ value: "val (50 images)", models: "#3" }] },
];

describe("the comparison report", () => {
  const asked: string[] = [];
  beforeEach(() => {
    setLang("en");
    asked.length = 0;
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const [path, query] = url.split("?");
      const papers = new URLSearchParams(query).get("papers");
      if (path === "/api/compare") asked.push(papers ?? "");
      const body = path === "/api/compare" ? { rows: papers ? [row, paper] : [row], checks: papers ? checks : [] }
        : path === "/api/leaderboard" ? [{ name: "YOLOX-S", recipe: "yolox_s_coco", task: "detect", metric_label: "box AP", published: 40.5, set: "COCO", images: 5000 }]
          : path === "/api/jobs/3" ? { id: 3, name: "mine", status: "done" } : path.endsWith("/metrics") ? { points: [], next: null } : [];
      return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
    }));
    vi.stubGlobal("WebSocket", class { close() {} });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  });

  it("adds a published model, says what cannot be compared, and exports", async () => {
    render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={["/compare?jobs=3"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
    const mine = within((await screen.findByRole("link", { name: "#3 mine" })).closest("tr")!);
    ["41.2", "A", "9.0M", "3.2 ms"].forEach((x) => expect(mine.getByText(x)).toBeTruthy());
    expect(screen.queryByRole("region", { name: "Can they be compared?" })).toBeNull(); // one model alone
    expect(screen.getByText("+12.5")).toBeTruthy();
    await screen.findByRole("option", { name: "YOLOX-S · box AP 40.5" });
    fireEvent.change(screen.getByLabelText("Add a published model"), { target: { value: "yolox_s_coco" } });
    const fair = within(await screen.findByRole("region", { name: "Can they be compared?" }));
    expect(fair.getByText("Not comparable")).toBeTruthy();
    expect(fair.getByText(/val \(50 images\)/)).toBeTruthy();
    expect(fair.queryByText("the same for all")).toBeNull();
    expect(screen.queryByRole("option", { name: "YOLOX-S · box AP 40.5" })).toBeNull();
    const url = new URL(screen.getByRole("link", { name: "Export CSV" }).getAttribute("href")!, "http://x");
    expect(url.pathname).toBe("/api/compare/export");
    expect(Object.fromEntries(url.searchParams)).toEqual({ jobs: "3", papers: "yolox_s_coco", lang: "en", format: "csv" });
    fireEvent.click(screen.getByRole("button", { name: "Remove YOLOX-S" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Can they be compared?" })).toBeNull());
    expect(asked.slice(0, 2)).toEqual(["", "yolox_s_coco"]);
  });
});
