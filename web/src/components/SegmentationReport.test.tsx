import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { AppRoutes } from "../App";
import type { SegmentationReport } from "../lib/api";
import contract from "../contract.json";
import { fitsProject, type TaskOptions } from "../lib/options";
import { hasArtifact } from "../pages/ExperimentDetail";
import { maskOutputs, sameImage } from "./MaskResults";
import { absentClasses, SegmentationReportView, sortSamples } from "./SegmentationReport";

const report: SegmentationReport = {
  task: "semantic_seg",
  classes: [{ id: 1, name: "background", color: "#202020" }, { id: 2, name: "square", color: "#e04040" }, { id: 5, name: "disc", color: "#40c040" }],
  metrics: { mIoU: 0.5, pixel_acc: 0.75, mean_acc: 0.6, val_loss: 0.4321 },
  per_class: [
    { index: 0, id: 1, name: "background", color: "#202020", iou: 0.75, acc: 0.9, gt_pixels: 100, pred_pixels: 110, present: true },
    { index: 1, id: 2, name: "square", color: "#e04040", iou: 0.25, acc: 0.3, gt_pixels: 20, pred_pixels: 10, present: true },
    { index: 2, id: 5, name: "disc", color: "#40c040", iou: null, acc: null, gt_pixels: 0, pred_pixels: 0, present: false },
  ],
  confusion: [[90, 10, 0], [14, 6, 0], [0, 0, 0]],
  num_samples: 3,
  samples: [
    { index: 0, file: "/d/b.jpg", width: 64, height: 96, pixel_acc: 0.9, mIoU: 0.8, labelled: 100, errors: 10, pred_file: "seg_preds/1.png" },
    { index: 1, file: "/d/a.jpg", width: 96, height: 64, pixel_acc: 0.5, mIoU: 0.3, labelled: 100, errors: 50, pred_file: "seg_preds/2.png" },
    { index: 2, file: "/d/c.jpg", width: 72, height: 112, pixel_acc: 0.6, mIoU: 0.3, labelled: 100, errors: 60 },
  ],
  best_metric: "mIoU", epoch: 3, best_epoch: 2,
};

const tasks = contract.project_options.tasks as Record<string, TaskOptions>;

describe("segmentation report helpers", () => {
  it("orders samples worst first, by wrong pixels or by name", () => {
    expect(sortSamples(report.samples, "worst").map((s) => s.index)).toEqual([2, 1, 0]);
    expect(sortSamples(report.samples, "errors").map((s) => s.index)).toEqual([2, 1, 0]);
    expect(sortSamples(report.samples, "name").map((s) => s.index)).toEqual([1, 0, 2]);
  });
  it("names the classes left out of mIoU", () => {
    expect(absentClasses(report)).toEqual(["disc"]);
  });
  it("matches recipes to project kinds", () => {
    expect(fitsProject("semantic_seg", tasks.semantic_seg)).toBe(true);
    expect(fitsProject("detect", tasks.semantic_seg)).toBe(false);
    expect(fitsProject("semantic_seg", tasks.detect)).toBe(false);
    expect(fitsProject("instance_seg", tasks.detect)).toBe(true);
    expect(fitsProject(undefined, tasks.detect)).toBe(true);
    expect(fitsProject("classify", tasks.classify)).toBe(true);
  });
  it("asks for a report only when the job wrote it", () => {
    const job = { artifacts: ["segmentation.json"] } as never;
    expect(hasArtifact(job, "segmentation.json", false)).toBe(true);
    expect(hasArtifact(job, "errors.json", true)).toBe(false);
    expect(hasArtifact({} as never, "errors.json", true)).toBe(true); // older server: the task decides
  });
  it("finds mask outputs and the overlay of the same image", () => {
    const info = { outputs: { masks: { type: "mask_output", files: ["masks/a.png", "masks/b.png"], overlays: ["overlay/a.jpg", "overlay/b.jpg"], classes: "masks/classes.json" }, json: { type: "json_output", file: "x.jsonl" } } } as never;
    const out = maskOutputs(info);
    expect(out).toHaveLength(1);
    expect(sameImage("masks/b.png", out[0].overlays)).toBe("overlay/b.jpg");
  });
});

describe("SegmentationReportView", () => {
  it("shows the metrics, per-class IoU, why a class is left out and opens a sample", async () => {
    setLang("en");
    render(<SegmentationReportView jobId={7} report={report} />);
    const metrics = screen.getByTestId("seg-metrics");
    expect(within(metrics).getByTestId("seg-mIoU").textContent).toBe("50.0%");
    expect(within(metrics).getByTestId("seg-pixel_acc").textContent).toBe("75.0%");
    const table = screen.getByTestId("seg-per-class");
    expect(within(table).getByText("not in val")).toBeTruthy();
    expect(within(table).getByText("25.0%")).toBeTruthy();
    expect(screen.getByTestId("seg-miou-rule").textContent).toContain("Left out of mIoU (absent and never predicted): disc.");
    const tiles = within(screen.getByTestId("seg-samples")).getAllByRole("button");
    expect(tiles).toHaveLength(3);
    fireEvent.click(tiles[1]); // a.jpg (worst order: c, a, b)
    const dlg = await screen.findByTestId("seg-sample");
    for (const k of ["image", "gt", "pred", "error"]) {
      expect(within(dlg).getByTestId(`seg-view-${k}`).getAttribute("src")).toBe(`/api/jobs/7/segmentation/samples/1/${k}`);
    }
  });
  it("shows only the image and ground truth when the prediction was not saved", async () => {
    setLang("en");
    render(<SegmentationReportView jobId={7} report={report} />);
    fireEvent.click(within(screen.getByTestId("seg-samples")).getAllByRole("button")[0]); // c.jpg
    const dlg = await screen.findByTestId("seg-sample");
    expect(within(dlg).queryByTestId("seg-view-pred")).toBeNull();
    expect(within(dlg).getByTestId("seg-view-gt")).toBeTruthy();
  });
});

// The experiment page requests only the reports a job wrote (no errors.json 404 for segmentation or for a
// detector whose error breakdown was skipped).
const base = { name: "run", priority: 0, gpus: 0, recipe: "/r.yaml", recipe_id: "r", overrides: [], extra_args: [], work_dir: "/w", sweep_id: null, created_at: 1, started_at: 2, finished_at: 3, pid: null, gpu_ids: [], exit_code: 0, error: "", resume: false, restarts: 0, latest: {}, command: ["cvlib"] };
let jobBody: Record<string, unknown> = {};
const calls: string[] = [];

beforeEach(() => {
  calls.length = 0;
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const path = url.split("?")[0];
    calls.push(path);
    const body = path === "/api/jobs/5" ? jobBody
      : path === "/api/jobs/5/segmentation" ? report
      : path === "/api/jobs/5/metrics" ? { names: [], last: 0, points: [] }
      : path === "/api/jobs/5/log" ? { text: "", offset: 0 }
      : path === "/api/system" ? { scheduler: { gpus: [] }, gpus: [] }
      : path === "/api/jobs" ? { jobs: [], next: null }
      : null;
    return body == null ? new Response("{}", { status: 404 }) : new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
  }));
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});

const renderJob = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={["/experiments/5"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
};

describe("experiment page artifacts", () => {
  it("a segmentation run loads segmentation.json only", async () => {
    setLang("en");
    jobBody = { ...base, id: 5, kind: "train", status: "done", task: "semantic_seg", artifacts: ["segmentation.json"] };
    renderJob();
    expect(await screen.findByTestId("seg-metrics")).toBeInTheDocument();
    expect(calls).toContain("/api/jobs/5/segmentation");
    expect(calls.some((c) => c.includes("errors.json") || c.endsWith("/classification") || c.endsWith("/result"))).toBe(false);
  });
});
