import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, expect, it, vi } from "vitest";

import i18n from "../i18n";
import { analysisApi, type Explored, type Profiled } from "../lib/analysis";
import { api, type Job } from "../lib/api";
import { ExploreView, ProfileView } from "./DataViews";
import { ExploreDialog } from "./ExploreDialog";
import { NO_TUNING, writeTuning } from "./FineTune";
import { PreviewResult } from "./PreviewResult";

const show = (e: ReactElement) => render(<QueryClientProvider client={new QueryClient()}><MemoryRouter>{e}</MemoryRouter></QueryClientProvider>);
const item = (key: string, split: string, id: number | null = null) => ({ key, split, text: "", path: null, item: id });
const explored = (a: string, b: string, pool: boolean): Explored => ({
  features: { name: "pixels", node: null, dims: 193 }, same: 0.98, splits: [{ name: a, count: 2, pool: false }, { name: b, count: 1, pool }],
  items: [item("one.png", a, 7), item("two.png", a), item("three.png", b)], sheets: null, neighbours: [[2, 1], [0, 2], [0, 1]], nearness: [[1, 0.5], [0.5, 0.4], [1, 0.4]],
  groups: [{ items: [0, 2], splits: [a, b], nearness: 1, texts_differ: false }], leaked: { [a]: { [b]: 1 }, [b]: { [a]: 1 } }, blank: [], outliers: [], suggested: [], like: null, notes: [],
});

beforeAll(async () => { await i18n.changeLanguage("en"); });
afterEach(() => vi.restoreAllMocks());

it("warns of validation pictures in the training data, once", () => {
  show(<ExploreView jobId={1} data={explored("train", "val", false)} />);
  expect(screen.getByRole("alert").querySelectorAll("li")).toHaveLength(1);
  expect(screen.getByRole("alert").textContent).toContain("1 pictures of validation are in training too");
});

it("does not warn of unlabelled copies, and shows what is most like a picture", () => {
  show(<ExploreView jobId={1} data={{ ...explored("labelled", "unlabelled", true), splits: [{ name: "unlabelled", count: 1, pool: true }, { name: "labelled", count: 2, pool: false }], leaked: { labelled: { unlabelled: 2 }, unlabelled: { labelled: 1 } } }} />);
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.queryByText(/2 pictures without labels/)).toBeNull();
  expect(screen.getByText(/1 pictures without labels are copies of ones in labelled/)).toBeTruthy();
  fireEvent.click(screen.getByTitle("one.png"));
  expect(screen.getByTestId("neighbours").querySelectorAll("button")).toHaveLength(2);
  expect(screen.getByRole("link", { name: "Open for labelling" }).getAttribute("href")).toBe("/annotate/7");
});

it("names the slowest stage", () => {
  const data: Profiled = { recipe: "r", device: "cpu", batch: 2, accumulate: 1, workers: 0, amp: "fp32", steps: 2, step_seconds: 0.1, samples_per_second: 20,
    stages: [{ name: "read", seconds: 0.08, share: 0.8 }, { name: "forward", seconds: 0.02, share: 0.2 }], bottleneck: "read", workers_needed: 8, checkpoint: { seconds: 0.1, bytes: 1024 },
    data: { read: 0.04, prepare: 0, samples: 1, slow: [] }, memory: { parts: [{ name: "parameters", bytes: 2048 }], peak: null, total: null }, parts: [], notes: [] };
  show(<ProfileView data={data} />);
  expect(screen.getByTestId("bottleneck").textContent).toBe("Reading files takes the most time: 80%");
  expect(screen.getByTestId("stages").querySelectorAll("li")).toHaveLength(2);
});

it("asks for the features of a trained model", async () => {
  vi.spyOn(api, "jobs").mockResolvedValue({ jobs: [{ id: 4, name: "mine", kind: "train", work_dir: "/r/4" } as Job], next: null });
  const add = vi.spyOn(analysisApi, "add").mockRejectedValue(new Error("no"));
  show(<ExploreDialog source={{ dataset: 3 }} name="d" onClose={() => undefined} />);
  await screen.findByRole("option", { name: "#4 mine" });
  fireEvent.change(screen.getByLabelText("What tells pictures apart"), { target: { value: "job:4" } });
  fireEvent.click(screen.getByRole("button", { name: "Queue" }));
  await waitFor(() => expect(add).toHaveBeenCalledWith({ analysis: "explore", jobs: [4], options: { dataset: 3, suggest: 20 } }));
});

it("writes LoRA and the teacher as overrides", () => {
  expect(writeTuning(NO_TUNING, () => "/r")).toEqual([]);
  expect(writeTuning({ rank: "8", teacher: "4", weight: "0.5" }, () => "C:\\r")).toEqual([
    "lora={rank: 8}", 'distill={teacher: {recipe: "C:\\\\r/recipe.yaml", path: "C:\\\\r/best.pt"}, output: 0.5}']);
});

it("shows samples with and without a picture", () => {
  show(<PreviewResult preview={{ batch: "[2, 3]", notes: ["look"], tiles: [{ image: "AAAA", text: "cat" }, { image: null, text: "1 | 2" }] }} />);
  expect(screen.getAllByRole("img")).toHaveLength(1);
  expect(screen.getByText("1 | 2")).toBeTruthy();
});
