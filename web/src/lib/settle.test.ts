import { describe, expect, it } from "vitest";

import type { Differences } from "./annotate";
import { all, labelledFrames, nextOpen, options, taken } from "./settle";

const d = { rows: [
  { first: 1, second: 11, iou: 0.9, differs: false },
  { first: 2, second: 12, iou: 0.7, differs: true },
  { first: 3, second: null, iou: 0, differs: true },
  { first: null, second: 13, iou: 0, differs: true },
] } as unknown as Differences;

describe("settling", () => {
  it("steps through the frames that anyone labelled", () => {
    const side = (...frames: number[]) => ({ annotations: frames.map((frame) => ({ shape_type: "bbox", frame })) });
    expect(labelledFrames({ whole: true, first: side(20, 0), second: side(5, 20) } as unknown as Differences)).toEqual([0, 5, 20]);
  });
  it("offers only what is there", () => {
    expect(d.rows.map(options)).toEqual([["first", "second", "none"], ["first", "second", "none"], ["first", "none"], ["second", "none"]]);
  });
  it("walks through the open rows and comes back to the ones that were passed over", () => {
    expect(nextOpen(d, {})).toBe(1);
    expect(nextOpen(d, { 2: "none" }, 2)).toBe(3);
    expect(nextOpen(d, { 2: "none", 3: "second" }, 3)).toBe(1);
    expect(nextOpen(d, { 1: "first", 2: "none", 3: "second" }, 3)).toBeNull();
  });
  it("keeps what is the same and what was chosen", () => {
    expect(taken(d, { 1: "second", 2: "none", 3: "second" })).toEqual({ first: [1], second: [12, 13] });
    expect(taken(d, all(d, "first"))).toEqual({ first: [1, 2, 3], second: [] });
    expect(taken(d, all(d, "second"))).toEqual({ first: [1], second: [12, 13] });
  });
});
