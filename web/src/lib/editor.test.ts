import { describe, expect, it } from "vitest";

import { formatAttrs, parseAttrs } from "../pages/Dataset";
import { parseNames, type Ann } from "./annotate";
import { accept, commit, fromCorners, hitTest, initHistory, moveBox, newBox, redo, resizeBox, toggleTag, undo } from "./editor";

const b = (x: number, y: number, w: number, h: number, extra: Partial<Ann> = {}): Ann => ({ ...newBox([x, y, w, h], 1), ...extra });

describe("history", () => {
  it("undoes and redoes, and a new edit drops the redo branch", () => {
    let h = initHistory([]);
    h = commit(h, [b(0, 0, 5, 5)]);
    h = commit(h, [b(0, 0, 5, 5), b(10, 10, 5, 5)]);
    h = undo(h);
    expect(h.present).toHaveLength(1);
    h = redo(h);
    expect(h.present).toHaveLength(2);
    h = undo(undo(h));
    expect(h.present).toEqual([]);
    expect(undo(h)).toBe(h);
    h = commit(h, [b(1, 1, 1, 1)]);
    expect(h.future).toEqual([]);
  });
});

describe("box geometry", () => {
  it("builds boxes from corners in any order, clipped to the image", () => {
    expect(fromCorners(50, 40, 10, -5, 100, 100)).toEqual([10, 0, 40, 40]);
    expect(fromCorners(90, 90, 120, 130, 100, 100)).toEqual([90, 90, 10, 10]);
  });
  it("moves inside the image and resizes from any handle", () => {
    expect(moveBox([10, 10, 20, 20], 100, -50, 100, 100)).toEqual([80, 0, 20, 20]);
    expect(resizeBox([10, 10, 20, 20], "se", 50, 40, 100, 100)).toEqual([10, 10, 40, 30]);
    expect(resizeBox([10, 10, 20, 20], "w", 40, 0, 100, 100)).toEqual([30, 10, 10, 20]); // dragged past the other side
    expect(resizeBox([10, 10, 20, 20], "n", 0, 0, 100, 100)).toEqual([10, 0, 20, 30]);
  });
  it("hits the smallest box under the point and skips hidden ones", () => {
    const anns = [b(0, 0, 100, 100), b(10, 10, 10, 10), b(10, 10, 5, 5, { status: "pending" })];
    expect(hitTest(anns, 12, 12)).toBe(2);
    expect(hitTest(anns, 12, 12, (a) => a.status !== "pending")).toBe(1);
    expect(hitTest(anns, 50, 50)).toBe(0);
    expect(hitTest(anns, 150, 50)).toBe(-1);
  });
});

describe("review and tags", () => {
  it("accepts one or all predictions and clears their flags", () => {
    const anns = [b(0, 0, 5, 5, { status: "pending", flag: "fp", source: "model" }), b(9, 9, 5, 5, { status: "pending" })];
    const one = accept(anns, 0);
    expect(one.map((a) => a.status)).toEqual(["accepted", "pending"]);
    expect(one[0].flag).toBe("");
    expect(one[0].source).toBe("model");
    expect(accept(anns).every((a) => a.status === "accepted")).toBe(true);
  });
  it("toggles image tags", () => {
    const on = toggleTag([], 3);
    expect(on).toEqual([expect.objectContaining({ shape_type: "tag", label_id: 3 })]);
    expect(toggleTag(on, 3)).toEqual([]);
  });
});

describe("text formats", () => {
  it("parses label names and attribute definitions", () => {
    expect(parseNames("car, person\nbike,car, ")).toEqual(["car", "person", "bike"]);
    const attrs = parseAttrs("occluded, weather:select(sunny|rain), note:text");
    expect(attrs).toEqual([
      { name: "occluded", type: "bool" },
      { name: "weather", type: "select", options: ["sunny", "rain"] },
      { name: "note", type: "text" },
    ]);
    expect(formatAttrs(attrs)).toBe("occluded:bool, weather:select(sunny|rain), note:text");
  });
});
