import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import i18n from "../i18n";
import { analysisApi, cropOf, curve, frequentClasses, thumbAt, type Features, type Pictures, type RobustModel } from "../lib/analysis";
import type { Job } from "../lib/api";
import { FeaturesView, PicturesView, RobustView } from "./AnalysisViews";
import { AnalyzeDialog } from "./AnalyzeDialog";
import { HeatCard } from "./HeatCard";
import { SampleChanges } from "./SampleChanges";

vi.mock("./Chart", () => ({ LineChartView: () => null }));
const show = (e: ReactElement) => render(<QueryClientProvider client={new QueryClient()}><MemoryRouter>{e}</MemoryRouter></QueryClientProvider>);
const model: RobustModel = { name: "m", task: "classify", metric: "top1", better: "higher", percent: true, images: 4, clean: 0.8,
  results: [{ name: "fog", group: "weather", values: [0.6, 0.4], mean: 0.5, kept: 0.625 }, { name: "rain", group: "weather", values: [0.4, null], mean: null, kept: null }] };

beforeAll(async () => { await i18n.changeLanguage("en"); });
afterEach(() => vi.restoreAllMocks());

describe("what the charts show", () => {
  it("averages a group only where every part of it is there", () => {
    expect(curve(model, [1, 3], "fog").map(([x, y]) => [x, Math.round(y)])).toEqual([[0, 80], [1, 60], [3, 40]]);
    expect(curve(model, [1, 3], "weather").map(([x, y]) => [x, Math.round(y)])).toEqual([[0, 80], [1, 50]]);
    expect(curve(model, [1, 3], "nothing")).toEqual([[0, 80]]);
  });
  it("colours the most frequent classes", () => expect(frequentClasses([5, 5, 1, null, 2, 2, 2, 9, 9])).toEqual([2, 5, 9]));
  it("finds a small picture on its sheet", () => {
    const s = { files: ["a.jpg", "b.jpg"], size: 128, columns: 10, rows: 10 };
    expect(thumbAt(s, 123)).toEqual({ file: "b.jpg", x: 3 * 128, y: 2 * 128 });
    expect(thumbAt(s, 200)).toBeNull();
  });
  it("makes an area from any two corners", () => {
    expect(cropOf([0.75, 0.5], [0.25, -1])).toEqual([0.25, 0, 0.5, 0.5]);
    expect(cropOf([0.5, 0.5], [0.501, 0.501])).toBeNull();
  });
});

it("shows every number of the robustness", () => {
  show(<RobustView data={{ strengths: [1, 3], seed: 0, limit: 4, done: 4, total: 5, models: [model] }} />);
  expect(within(screen.getByTestId("robust-table")).getAllByRole("row")[1].textContent).toBe("mFog80.0%60.0%40.0%50.0%63%");
  expect(screen.getByText("4 of 5 evaluations")).toBeTruthy();
});

it("shows the picture of a dot, and keeps it after a click", () => {
  const data: Features = { keys: ["a.jpg", "b.jpg"], labels: [0, 1], classes: ["cat", "dog"], sheets: { files: ["s.jpg"], size: 128, columns: 10, rows: 10 },
    models: [{ name: "m", task: "classify", node: "pool", dims: 8, pca: [[0, 0], [1, 1]], explained: [0.6, 0.3], tsne: [[0, 0], [1, 1]], scores: [1, 0], scored_by: "top1", better: "higher", neighbours: 0.5 }] };
  show(<FeaturesView jobId={3} data={data} />);
  expect(screen.getByText(/approximation/)).toBeTruthy();
  const map = screen.getByTestId("feature-map");
  map.getBoundingClientRect = () => ({ left: 0, top: 0, width: 420, height: 420 }) as DOMRect;
  fireEvent.click(map, { clientX: 406, clientY: 14 }); // up is up: the second dot is at the top right
  fireEvent.pointerLeave(map);
  expect(screen.getByText("b.jpg")).toBeTruthy();
  expect(screen.getByTestId("feature-thumb").style.backgroundPosition).toBe("-128px 0px");
  fireEvent.click(map, { clientX: 210, clientY: 210 });
  expect(screen.queryByText("b.jpg")).toBeNull();
});

const cellOf = (image: string | null, score: number | null = null) => ({ image, text: "note", score });
const pictures: Pictures = { models: [{ name: "one", task: "seg", scored_by: "mIoU", better: "higher" }, { name: "two", task: "seg", scored_by: "mIoU", better: "higher" }], left_out: [],
  rows: ["x", "y"].map((key) => ({ key, input: cellOf(`pictures/${key}-i.png`), truth: null, models: [cellOf(`pictures/${key}-0.png`, 0.5), null] })) };

it("makes a figure of the ticked rows", async () => {
  URL.createObjectURL = vi.fn(() => "blob:x");
  URL.revokeObjectURL = vi.fn();
  const figure = vi.spyOn(analysisApi, "figure").mockResolvedValue({ file: new Blob(["x"]), notes: ["small"] });
  show(<PicturesView jobId={3} data={pictures} finished />);
  fireEvent.click(screen.getByRole("checkbox", { name: "y" }));
  fireEvent.click(screen.getByRole("button", { name: "Make a figure (1)" }));
  await screen.findByText("small");
  expect(figure.mock.calls[0][2]).toMatchObject({ rows: ["x"], columns: [0, 1], show_input: true, show_truth: false });
  fireEvent.change(screen.getByLabelText("Label of one"), { target: { value: "Ours" } });
  fireEvent.change(screen.getByLabelText("width %"), { target: { value: "50" } });
  fireEvent.click(screen.getByRole("button", { name: "Save SVG" }));
  await waitFor(() => expect(figure).toHaveBeenCalledWith(3, "svg", expect.objectContaining({ labels: { 0: "Ours" }, crops: { x: [0, 0, 0.5, 1] }, dpi: 300 })));
});

it("queues what was chosen", async () => {
  vi.spyOn(analysisApi, "options").mockResolvedValue({ corruptions: [{ name: "fog", group: "weather" }, { name: "mine.stripes", group: "own" }], strengths: [1, 2, 3, 4, 5], max_models: 6, max_samples: 60 });
  const add = vi.spyOn(analysisApi, "add").mockResolvedValue({ id: 9 } as Job);
  show(<AnalyzeDialog jobs={[{ id: 1, name: "a" }, { id: 2, name: "b" }]} open onOpenChange={() => {}} />);
  fireEvent.click(await screen.findByLabelText("Fog"));
  fireEvent.click(screen.getByLabelText("5"));
  expect(screen.getByText("10 evaluations")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Queue" }));
  await waitFor(() => expect(add).toHaveBeenCalledWith({ analysis: "robust", jobs: [1, 2], options: { corruptions: ["mine.stripes"], strengths: [1, 2, 3, 4], seed: 0 } }));
});

it("tells why a part has no map, and states what a map cannot show", async () => {
  vi.spyOn(analysisApi, "parts").mockResolvedValue({ parts: [{ id: "conv", type: "Conv2d", shape: [1, 4, 8, 8], gradcam: null, attention: "it has no attention layer" }, { id: "fc", type: "Linear", shape: [1, 3], gradcam: "keeps no places", attention: "it has no attention layer" }], classes: ["cat"] });
  show(<HeatCard ask={{ file: new Blob(["x"]), recipe: "r", weights: "w" }} />);
  expect(screen.getByText(/does not prove/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Look" }));
  const fc = (await screen.findByRole("option", { name: "fc · Linear 1×3" })) as HTMLOptionElement;
  expect([fc.disabled, fc.title]).toEqual([true, "keeps no places"]);
  fireEvent.change(screen.getByLabelText("Method"), { target: { value: "attention" } });
  expect(screen.getByText("it has no attention layer")).toBeTruthy();
  expect((screen.getByRole("button", { name: "Show" }) as HTMLButtonElement).disabled).toBe(true);
});

it("lists the samples that changed", async () => {
  vi.spyOn(analysisApi, "samples").mockResolvedValue({ name: "top1", better: "higher", names: ["a", "b"], better_count: 1, worse_count: 1, same_count: 0, mean: -0.25, total: 2, rows: [{ key: "x", a: 1, b: 0, change: -1 }, { key: "y", a: 0, b: 0.5, change: 0.5 }] });
  show(<SampleChanges jobs={[{ id: 1, name: "a" }, { id: 2, name: "b" }] as Job[]} />);
  await screen.findByText(/1 better, 1 worse/);
  fireEvent.change(screen.getByLabelText("Show"), { target: { value: "better" } });
  expect(within(screen.getByTestId("samples")).getAllByRole("row").slice(1).map((r) => r.textContent)).toEqual(["y0.00000.5000+0.5000"]);
});
