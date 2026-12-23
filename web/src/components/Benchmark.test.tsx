import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";

import "../i18n";
import { BenchmarkBoard } from "./Benchmark";

const row = (task: string, name: string, more = {}) => ({
  name, task, family: "resnet", recipe: name.toLowerCase(), recipe_id: `builtin/recipes/${name}.yaml`, weights: name, metric: "m", metric_label: "Top-1",
  set: "Set", images: 5000, published: 71.5, input: 224, source: "paper", note: null, params: null, gflops: null, speed: null, measured: null, verified: false, trial: null, ...more,
});

const json = { "content-type": "application/json" };

afterEach(() => vi.unstubAllGlobals());

it("shows a task's models and queues a trial of the picked ones", async () => {
  const sent: unknown[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") {
      sent.push([url, JSON.parse(String(init.body))]);
      return new Response(JSON.stringify({ jobs: [{ id: 3 }], errors: [{ recipe: "r2", error: "no validation data" }] }), { status: 201, headers: json });
    }
    return new Response(JSON.stringify([row("detect", "D1"), row("classify", "R1", { trial: { value: 70.2, images: 50, job: 9 } }), row("classify", "R2")]), { headers: json });
  }));
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><BenchmarkBoard /></MemoryRouter></QueryClientProvider>);
  await screen.findByText("D1");
  expect(screen.queryByText("R1")).toBeNull();
  fireEvent.click(screen.getByRole("tab", { name: /1\b.*|classification/i, selected: false }));
  await screen.findByText("R1");
  expect(screen.getByText("#9").getAttribute("href")).toBe("/experiments/9");
  const boxes = screen.getAllByRole("checkbox");
  fireEvent.click(boxes[0]);
  fireEvent.change(screen.getByRole("spinbutton"), { target: { value: "20" } });
  fireEvent.click(screen.getByRole("button", { name: /2/ }));
  await waitFor(() => expect(sent).toEqual([["/api/leaderboard/run", { recipes: ["r1", "r2"], kind: "eval", limit: 20 }]]));
  expect((await screen.findByRole("alert")).textContent).toContain("no validation data");
});
