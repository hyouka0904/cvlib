import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { AppRoutes } from "../App";
import type { StudyRow, StudyTable } from "../lib/api";

let sent: { url: string; body: unknown }[];
let answers: Record<string, unknown>;
beforeEach(() => {
  setLang("en");
  [sent, answers] = [[], {}];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") sent.push({ url, body: JSON.parse(init.body as string) });
    return new Response(JSON.stringify(answers[url.split("?")[0]] ?? []), { headers: { "content-type": "application/json" } });
  }));
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});
const open = (path: string) => render(
  <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter></QueryClientProvider>);

const row = (name: string, values: number[], more: Partial<StudyRow> = {}): StudyRow => ({
  name, baseline: false, params: 1000, total: 3, used: values.length, stopped: 0,
  jobs: [0, 1, 2].map((i) => ({ id: i + 1, name, seed: i, status: i < values.length ? "done" : "failed", value: values[i] ?? null, progress: null, used: i < values.length, stop_reason: "", error: "" })),
  metrics: values.length ? { AP: { n: values.length, mean: 0.5, std: 0.01, low: 0.48, high: 0.52 } } : {}, values: { AP: values }, text: values.length ? { AP: "50.0 ± 1.0" } : {}, rank: {}, seeds_test: null, samples_test: null, ...more });
const table: StudyTable = {
  id: 4, name: "ablation", recipe: "yolox", task: "detect", metric: "AP", better: "higher", baseline: "baseline", study: true, finished: false, stop: { after: 0.3, margin: 0.1, others: 3 }, seeds: [0, 1, 2],
  metrics: [{ name: "AP", better: "higher", percent: true, digits: 1 }, { name: "AP50", better: "higher", percent: true, digits: 1 }], parts: [{ part: "node:neck", cells: [true, false] }],
  rows: [row("baseline", [0.49, 0.5, 0.51], { baseline: true }), row("no neck", [0.4, 0.41], { rank: { AP: 2 }, seeds_test: { mean: -0.095, low: -0.11, high: -0.08, p: 0.0002, verdict: "worse", text: "worse" }, samples_test: { mean: -0.1, low: null, high: null, p: null, verdict: "too_few", text: "too few samples" } })],
  samples: { name: "AP of the image", better: "higher", n: 9 }, notes: ["no neck: 2 of 3 trainings (1 failed)"],
};

it("shows a study with its differences, and exports the chosen columns", async () => {
  answers["/api/studies/4"] = table;
  open("/studies/4");
  const t = within(await screen.findByTestId("study-table"));
  const cells = within(t.getByRole("row", { name: /no neck/ }));
  expect(cells.getByText(/−9\.5/).textContent).toBe("−9.5 [−11.0, −8.0]");
  expect(cells.getByText(/−0\.100/)).toBeTruthy(); // the score of an image has a unit of its own
  expect(cells.getByLabelText("without it")).toBeTruthy();
  expect(cells.getByTitle("p = < 0.001 (corrected)").textContent).toBe("worse");
  expect(screen.getByText("no neck: 2 of 3 trainings (1 failed)")).toBeTruthy();
  fireEvent.click(screen.getByLabelText("AP50"));
  expect(screen.getByRole("link", { name: "LaTeX" }).getAttribute("href")).toBe("/api/studies/4/export?format=tex&lang=en&metrics=AP");
  expect((screen.getByLabelText("AP") as HTMLInputElement).disabled).toBe(true);
});

it("is there before anything has finished", async () => {
  answers["/api/studies/4"] = { ...table, metric: "", metrics: [], samples: null, rows: [row("baseline", [], { baseline: true }), row("no neck", [])] };
  open("/studies/4");
  expect(await screen.findByTestId("study-table")).toBeTruthy();
  expect(screen.queryByRole("link", { name: "LaTeX" })).toBeNull();
});

it("makes a study: parts to take out, other variants, a check, and the queue", async () => {
  answers["/api/jobs"] = { jobs: [], next: null };
  answers["/api/system"] = { scheduler: { gpus: [] } };
  answers["/api/recipes"] = [{ id: "builtin/recipes/a.yaml", name: "a_smoke", task: "detect" }];
  answers["/api/studies/parts"] = { nodes: [{ id: "neck", type: "FPN", group: null, out: ["8x8x8"], without: "node:neck", problem: "" }, { id: "cat", type: "Concat", group: null, out: ["8x8x8"], without: "node:cat", problem: "channels" }], losses: [], augment: [{ name: "hflip", value: 0.5, without: "aug:hflip" }], settings: [] };
  answers["/api/studies/check"] = { jobs: 6, seeds: [0, 1], errors: ["x: wrong"], variants: [{ name: "baseline", params: 10, changes: [], errors: [], warnings: ["no data"] }, { name: "x", params: null, changes: [], errors: ["wrong"], warnings: ["no data"] }] };
  open("/experiments?new=builtin/recipes/a.yaml");
  const d = within(await screen.findByRole("dialog"));
  fireEvent.click(d.getByRole("radio", { name: "Seeds and ablation" }));
  fireEvent.click(await d.findByLabelText(/^neck/));
  expect((d.getByLabelText(/^cat/) as HTMLInputElement).disabled).toBe(true);
  fireEvent.click(d.getByLabelText(/^hflip/));
  fireEvent.change(d.getByLabelText("Random seeds"), { target: { value: "x" } });
  expect(d.getByRole("alert").textContent).toMatch(/^Seeds/);
  fireEvent.change(d.getByLabelText("Random seeds"), { target: { value: "2" } });
  fireEvent.change(d.getByLabelText("Other variants (one per line)"), { target: { value: "x: optim.lr=1" } });
  fireEvent.click(d.getByLabelText("End clearly worse trainings early"));
  const add = d.getByRole("button", { name: "Queue 8 trainings" }) as HTMLButtonElement;
  fireEvent.click(d.getByRole("button", { name: "Check" }));
  expect(await d.findByText("wrong")).toBeTruthy();
  expect(add.disabled).toBe(true);
  fireEvent.change(d.getByLabelText("Other variants (one per line)"), { target: { value: "x: optim.lr=2" } }); // not checked yet
  expect(add.disabled).toBe(false);
  answers["/api/studies"] = { id: 4, jobs: 8 };
  answers["/api/studies/4"] = table;
  fireEvent.click(add);
  await waitFor(() => expect(sent.at(-1)!.url).toBe("/api/studies"));
  expect(sent.at(-1)!.body).toEqual({ gpus: null, priority: null, try_first: false, study: { recipe: "builtin/recipes/a.yaml", name: null, seeds: 2, baseline: "baseline", set: [], stop: { after: 0.3, margin: 0.1, others: 3 },
    variants: { "without neck": { without: ["node:neck"] }, "without hflip": { without: ["aug:hflip"] }, x: { set: ["optim.lr=2"] } } } });
  expect(await screen.findByTestId("study-table")).toBeTruthy();
});
