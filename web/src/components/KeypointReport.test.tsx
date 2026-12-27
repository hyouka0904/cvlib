import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import type { KeypointReport, KptSample } from "../lib/api";
import contract from "../contract.json";
import { fitsProject, type TaskOptions } from "../lib/options";
import { metricCharts } from "../pages/ExperimentDetail";
import { imageOutputs, type ImageRecord } from "./ImageResults";
import { KeypointReportView, sortKptSamples } from "./KeypointReport";

const inst = (pck: number | null, pred: boolean) => ({
  bbox: [0, 0, 10, 20], crop_box: [0, 0, 10, 20], norm: 20, pck,
  gt: [[2, 2, 2], [8, 2, 1], [0, 0, 0]],
  pred: pred ? [[2.5, 2, 0.9], [12, 2, 0.4], [5, 5, 0.1]] : null,
  errors: pred ? [0.5, 4, null] : [null, null, null],
  correct: pred ? [true, false, null] : [false, false, null],
});
const sample = (index: number, file: string, pck: number | null, err: number | null, misses = 0): KptSample => ({
  index, file, width: 40, height: 30, instances: [inst(pck, misses === 0)], pck, mean_error_px: err, misses,
});
const report: KeypointReport = {
  task: "keypoint",
  skeleton: { keypoints: ["top", "left", "right"], edges: [[0, 1], [0, 2]], flip_pairs: [[1, 2]], sigmas: [0.1, 0.2, 0.2] },
  metrics: { PCK: 0.5, "PCK@0.05": 0.25, "PCK@0.1": 0.5, "PCK@0.2": 0.75, PCK_visible: 0.6, NME: 0.11, mean_error_px: 2.25, OKS_AP: 0.4, OKS_AP50: 0.7 },
  per_keypoint: [
    { index: 0, name: "top", PCK: 1, counted: 2, mean_error_px: 0.5, visible: 2, occluded: 0 },
    { index: 1, name: "left", PCK: 0, counted: 2, mean_error_px: 4, visible: 0, occluded: 2 },
    { index: 2, name: "right", PCK: null, counted: 0, mean_error_px: null, visible: 0, occluded: 0 },
  ],
  num_instances: 3, num_samples: 3,
  samples: [sample(0, "/d/b.png", 0.5, 2.25), sample(1, "/d/a.png", 0.5, 3), sample(2, "/d/c.png", 0, null, 1)],
  best_metric: "PCK", box_source: "detections",
  pck_rule: { thr: 0.1, norm: "max(w, h) of the ground-truth box", counted: "visibility 2 and 1", misses: "a ground truth without a matched detection counts all its points as wrong" },
  oks: { sigmas: [0.1, 0.2, 0.2], keypoints: ["top", "left", "right"], area: "ground-truth box area" },
};

const tasks = contract.project_options.tasks as Record<string, TaskOptions>;

describe("keypoint report", () => {
  it("orders images: misses, then lowest PCK, then largest error", () => {
    expect(sortKptSamples(report.samples, "worst").map((s) => s.index)).toEqual([2, 1, 0]);
    expect(sortKptSamples(report.samples, "error").map((s) => s.index)).toEqual([1, 0, 2]);
    expect(sortKptSamples(report.samples, "name").map((s) => s.index)).toEqual([1, 0, 2]);
  });

  it("shows PCK, the rule, the box source and OKS, and opens the per-image viewer", async () => {
    setLang("en");
    render(<KeypointReportView jobId={9} report={report} />);
    expect(screen.getByTestId("kpt-m-PCK").textContent).toBe("50.0%");
    expect(screen.getByTestId("kpt-m-OKS_AP").textContent).toBe("40.0%");
    const rule = screen.getByTestId("kpt-rule").textContent ?? "";
    expect(rule).toContain("detector boxes matched to the ground truth");
    expect(rule).toContain("within 0.1 × max(w, h) of the ground-truth box");
    expect(rule).toContain("best.pt is the epoch with the highest PCK (PCK@0.1)");
    const table = screen.getByTestId("kpt-per-keypoint-report");
    expect(within(table).getByText("100.0%")).toBeTruthy();
    expect(within(table).getAllByText("—").length).toBeGreaterThan(0); // never counted
    const rows = within(screen.getByTestId("kpt-samples")).getAllByRole("button");
    expect(rows[0].textContent).toContain("c.png"); // the miss first
    fireEvent.click(rows[1]);
    const viewer = await screen.findByTestId("kpt-viewer");
    expect(within(viewer).getByRole("img").getAttribute("src")).toBe("/api/jobs/9/keypoints/samples/1/image");
    expect(within(viewer).getAllByTestId("kpt-error-line")).toHaveLength(2); // the unlabelled point has none
    const errs = within(viewer).getByTestId("kpt-viewer-errors");
    expect(within(errs).getByText("4.0")).toBeTruthy();
    expect(within(errs).getByText("not counted")).toBeTruthy();
  });

  it("says when OKS AP is not reported", () => {
    setLang("en");
    render(<KeypointReportView jobId={9} report={{ ...report, oks: null, box_source: "gt", metrics: { PCK: 0.5 } }} />);
    expect(screen.getByTestId("kpt-rule").textContent).toContain("No OKS AP: the skeleton has no sigmas.");
    expect(screen.getByTestId("kpt-rule").textContent).toContain("ground-truth boxes");
  });
});

describe("keypoint wiring", () => {
  it("matches keypoint models to keypoint projects only", () => {
    expect(fitsProject("keypoint", tasks.keypoint)).toBe(true);
    expect(fitsProject("detect", tasks.keypoint)).toBe(false);
    expect(fitsProject("keypoint", tasks.detect)).toBe(false);
    expect(fitsProject("detect", tasks.keypoint, true)).toBe(true); // training a detector on the instance boxes
  });
  it("charts PCK at every threshold together", () => {
    const charts = metricCharts(["PCK", "PCK@0.05", "PCK@0.2", "val_loss"], false, (k) => k);
    expect(charts[0]).toEqual({ title: "PCK", names: ["PCK", "PCK@0.05", "PCK@0.2"] });
  });
  it("reads the JSON output of a keypoint pipeline", () => {
    const info = { outputs: { json: { type: "json_output", file: "keypoints.jsonl" }, image_out: { type: "image_output", files: ["a.jpg"] } },
      pipeline: { nodes: { json: { type: "json_output", inputs: { keypoints: "kp.keypoints" } } } } } as never;
    expect(imageOutputs(info)).toEqual({ json: ["keypoints.jsonl"], images: ["a.jpg"] });
    const rec: ImageRecord = { sequence: "s", frame: 0, source: "a.jpg", keypoints: [{ index: 0, det_box: [1, 2, 3, 4], det_label: 0, det_score: 0.9, skip_reason: "empty crop" }] };
    expect(rec.keypoints?.[0].skip_reason).toBe("empty crop");
  });
});
