import { describe, expect, it } from "vitest";

import en from "../locales/en.json";
import zh from "../locales/zh-TW.json";
import { api, parseGrid, splitArgs } from "./api";
import { eta, fmtBytes, fmtDuration, fmtParams } from "./format";
import { seriesOf } from "./useJobMetrics";

describe("parseGrid", () => {
  it("parses one parameter per line and keeps numbers numeric", () => {
    expect(parseGrid("optim.lr=0.005, 0.01\ntrain.batch=16,32\naugment.pipeline=yolox")).toEqual({
      "optim.lr": [0.005, 0.01],
      "train.batch": [16, 32],
      "augment.pipeline": ["yolox"],
    });
  });
  it("rejects lines without values", () => {
    expect(() => parseGrid("optim.lr")).toThrow();
    expect(() => parseGrid("optim.lr=")).toThrow();
  });
});

describe("splitArgs", () => {
  it("honours quotes", () => {
    expect(splitArgs(`--weights "my weights.pt" --iters 0 'a b'`)).toEqual(["--weights", "my weights.pt", "--iters", "0", "a b"]);
  });
});

describe("format", () => {
  it("formats parameter counts and bytes", () => {
    expect(fmtParams(8968255)).toBe("9.0M");
    expect(fmtParams(912200)).toBe("912.2K");
    expect(fmtParams(null)).toBe("—");
    expect(fmtBytes(1536)).toBe("1.5 KB");
  });
  it("estimates remaining time from progress", () => {
    expect(eta(1000, 0.25, 1100)).toBeCloseTo(300);
    expect(eta(null, 0.5)).toBeNull();
    expect(eta(1000, 1, 1100)).toBeNull();
  });
});

describe("seriesOf", () => {
  it("sorts by step and keeps the newest value of a step logged twice (a resumed run)", () => {
    const pt = (step: number, value: number) => ({ step, phase: "train", name: "loss", value, time: 0 });
    expect(seriesOf([pt(1, 5), pt(3, 3), pt(2, 4), pt(3, 2.5)], "loss")).toEqual([{ name: "loss", data: [[1, 5], [2, 4], [3, 2.5]] }]);
  });
  it("splits a metric by phase", () => {
    const pts = [
      { step: 1, phase: "train", name: "loss", value: 2 },
      { step: 2, phase: "train", name: "loss", value: 1 },
      { step: 2, phase: "val", name: "loss", value: 1.5 },
      { step: 2, phase: "val", name: "AP", value: 0.3 },
    ];
    expect(seriesOf(pts, "loss")).toEqual([
      { name: "loss (train)", data: [[1, 2], [2, 1]] },
      { name: "loss (val)", data: [[2, 1.5]] },
    ]);
    expect(seriesOf(pts, "AP")).toEqual([{ name: "AP", data: [[2, 0.3]] }]);
  });
});

describe("locales", () => {
  const keys = (o: object, prefix = ""): string[] =>
    Object.entries(o).flatMap(([k, v]) => (typeof v === "object" ? keys(v, `${prefix}${k}.`) : [`${prefix}${k}`]));
  // plural forms differ by language (English has _one and _other, Chinese only _other)
  const base = (o: object) => [...new Set(keys(o).map((k) => k.replace(/_(one|other)$/, "")))].sort();
  it("English and Traditional Chinese have the same keys", () => {
    expect(base(zh)).toEqual(base(en));
    expect(keys(zh).filter((k) => k.endsWith("_one"))).toEqual([]);
  });
  it("every key the code asks for by name exists", () => {
    const sources = import.meta.glob(["../**/*.{ts,tsx}", "!../**/*.test.*"], { query: "?raw", import: "default", eager: true }) as Record<string, string>;
    const known = new Set(base(en));
    const missing = Object.entries(sources).flatMap(([file, text]) =>
      [...text.matchAll(/\bt\(\s*"([A-Za-z0-9_.]+)"/g)].map((m) => m[1]).filter((k) => !known.has(k)).map((k) => `${file}: ${k}`));
    expect(missing).toEqual([]);
  });
});

describe("predictOutput", () => {
  it("finds the output and detections files, in either flag form", async () => {
    const { predictOutput } = await import("../pages/ExperimentDetail");
    expect(predictOutput(["python", "-m", "cvlib", "predict", "r", "a.jpg", "--output", "/w/7/output.jpg", "--save", "/w/7/detections.json"]))
      .toEqual({ file: "output.jpg", json: "detections.json" });
    expect(predictOutput(["python", "predict", "--output=C:\\w\\out.mp4"])).toEqual({ file: "out.mp4", json: null });
    expect(predictOutput(["python", "predict", "a.jpg"])).toBeNull();
    expect(predictOutput(null)).toBeNull();
  });
});

describe("matchTags", () => {
  it("keeps ids by name, and by position for a renamed tag", async () => {
    const { matchTags } = await import("../pages/Dataset");
    const old = [{ id: 5, name: "night" }, { id: 6, name: "rain" }];
    expect(matchTags(old, ["night", "rainy", "fog"])).toEqual([{ id: 5, name: "night" }, { id: 6, name: "rainy" }, { id: undefined, name: "fog" }]);
    expect(matchTags(old, ["rain", "dusk"])).toEqual([{ id: 6, name: "rain" }, { id: undefined, name: "dusk" }]);
    expect(matchTags(old, [])).toEqual([]);
  });
});

describe("durations and file links", () => {
  const t = ((k: string, o: { n: number }) => `${o.n}${k.slice(5)}`) as never;
  it("never shows sixty minutes", () => {
    expect(fmtDuration(7199, t)).toBe("2h 0m");
    expect(fmtDuration(3599, t)).toBe("1h 0m");
    expect(fmtDuration(3540, t)).toBe("59m");
  });
  it("escapes file names but keeps the folders", () => {
    expect(api.fileUrl(3, "outputs/images/a #1 50%.jpg")).toBe("/api/jobs/3/files/outputs/images/a%20%231%2050%25.jpg");
  });
});
