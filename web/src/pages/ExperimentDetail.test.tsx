import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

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
