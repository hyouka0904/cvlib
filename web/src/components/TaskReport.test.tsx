import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import "../i18n";
import type { TaskReport } from "../lib/api";
import { RecipeOptions } from "./RecipeOptions";
import { TaskReportView, fmtMetric } from "./TaskReport";

const report: TaskReport = {
  task: "multilabel", best_metric: "mAP", metrics: { mAP: 0.7123, err: 0.0123 },
  metric_info: { mAP: { better: "higher", percent: true }, err: { better: "lower", percent: false } },
  tables: [{ title: "per_class", columns: ["class", "images", "AP"], rows: [["cat", 3, 0.5], ["dog", 0, null]] }],
  samples: [{ name: "a #1.jpg", score: 0.9, note: "missed: cat", image: "samples/000.jpg" }],
  num_samples: 4, epoch: 3, best_epoch: 2,
};

describe("TaskReportView", () => {
  it("shows metrics with their direction, tables and the worst samples", () => {
    render(<TaskReportView jobId={7} report={report} />);
    expect(screen.getByTestId("report-mAP").textContent).toBe("71.2%");
    expect(screen.getByTestId("report-err").textContent).toBe("0.0123");
    expect(screen.getByText("err ↓")).toBeTruthy();
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("row").map((r) => r.textContent)).toEqual([expect.any(String), "cat30.500", "dog0—"]);
    const img = screen.getByAltText("a #1.jpg") as HTMLImageElement;
    expect(img.getAttribute("src")).toBe("/api/jobs/7/files/samples/000.jpg?epoch=3");
    fireEvent.click(img);
    expect(within(screen.getByRole("dialog")).getByText("missed: cat")).toBeTruthy();
  });

  it("formats numbers so that two runs can be told apart", () => {
    expect([fmtMetric(0.5, true), fmtMetric(123.456, false), fmtMetric(2.345, false), fmtMetric(null, true)]).toEqual(["50.0%", "123.5", "2.35", "—"]);
  });
});

it("groups recipes by task", () => {
  render(<select><RecipeOptions recipes={[{ id: "a", name: "a", task: "detect" }, { id: "b", name: "b", task: "multilabel" }, { id: "c", name: "c", task: "detect" }]} /></select>);
  expect(screen.getAllByRole("group").map((g) => g.querySelectorAll("option").length)).toEqual([2, 1]);
});
