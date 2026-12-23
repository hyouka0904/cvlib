import { describe, expect, it } from "vitest";

import type { Ann, MaskFrames } from "./annotate";
import { GOOD_TAG, hitTest, markGood, moveRotated, newShape, normAngle, rejectAll, resizeRotated, rotatedCorners, rotatedHandle, shapeBox, turnHandle, turnTo, withDefect } from "./editor";
import { classPixels, freeSegment, mergeStuff, segmentColor, targetSegment } from "./segments";
import { histogram } from "./semseg";
import { nextOf, objectColor, objectList, spans } from "./videomask";

const near = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 6));

describe("rotated boxes", () => {
  it("turns corners clockwise on the screen", () => {
    near(rotatedCorners([10, 10, 8, 4, 0]), [6, 8, 14, 8, 14, 12, 6, 12]);
    near(rotatedCorners([10, 10, 8, 4, 90]), [12, 6, 12, 14, 8, 14, 8, 6]);
    near(turnHandle([10, 10, 8, 4, 90], 5), [17, 10]);
  });
  it("keeps the opposite side in place when resized, at any angle", () => {
    for (const deg of [0, 30, 135, -70]) {
      const g = [50, 40, 30, 20, deg];
      for (const [h, other] of [["se", "nw"], ["n", "s"], ["w", "e"], ["ne", "sw"]] as const) {
        const out = resizeRotated(g, h, 90, 77);
        near(rotatedHandle(out, other), rotatedHandle(g, other));
        expect(out[4]).toBe(deg);
        expect(Math.min(out[2], out[3])).toBeGreaterThan(0);
      }
      near(resizeRotated(g, "se", ...rotatedHandle(g, "se")), g);
    }
  });
  it("turns towards the pointer and snaps", () => {
    expect(turnTo([0, 0, 4, 2, 0], 10, 0)[4]).toBeCloseTo(90);
    expect(turnTo([0, 0, 4, 2, 0], 0, 10)[4]).toBeCloseTo(180);
    expect(turnTo([0, 0, 4, 2, 0], 10, -9, true)[4]).toBe(45);
    expect([normAngle(181), normAngle(-180), normAngle(720)]).toEqual([-179, 180, 0]);
  });
  it("is found by its area and stays with its centre on the image", () => {
    const a = newShape("rotated_box", [50, 50, 40, 4, 45], 1);
    expect(hitTest([a], 60, 60)).toBe(0);
    expect(hitTest([a], 60, 40)).toBe(-1); // inside the upright outline only
    const [, , w, h] = shapeBox(a);
    expect(w).toBeCloseTo(h);
    expect(moveRotated([50, 50, 40, 4, 45], 500, -500, 100, 80)).toEqual([100, 0, 40, 4, 45]);
  });
});

describe("texts and anomalies", () => {
  const box = (attributes: Ann["attributes"], status: Ann["status"] = "pending"): Ann => ({ ...newShape("rotated_box", [5, 5, 4, 2, 0], 1), attributes, status, confidence: 0.4 });
  it("keeps a drawn box when the text read in it is refused", () => {
    const out = rejectAll([box({ text: "x", _drawn: true }), box({ text: "y" }), box({ text: "z" }, "accepted")]);
    expect(out.map((a) => [a.status, a.attributes])).toEqual([["accepted", { text: "" }], ["accepted", { text: "z" }]]);
  });
  it("lets an image be normal or have defects", () => {
    const good = markGood([newShape("polygon", [0, 0, 1, 0, 1, 1], 1), { ...newShape("bbox", [], 2), shape_type: "tag" }]);
    expect(good.map((a) => [a.shape_type, a.label_id, a.status])).toEqual([["tag", GOOD_TAG, "accepted"]]);
    expect(markGood(good)).toEqual([]); // pressed again
    expect(withDefect(good)).toEqual([]);
    expect(markGood(good.map((a) => ({ ...a, status: "pending" as const })))[0].status).toBe("accepted");
  });
});

describe("panoptic segments", () => {
  const classes = [{ id: 1, color: "#ff0000" }, { id: 2, color: "#00ff00", isthing: false }];
  const none = new Uint8Array(4);
  it("gives new pixels their segment", () => {
    const label = Uint8Array.from([1, 3, 0, 0]), table = { 1: 1, 3: 2 };
    expect(freeSegment(label, Uint8Array.from([2, 0, 0, 0]))).toBe(4);
    expect(targetSegment(label, none, table, classes[1], null)).toBe(3); // the one sky
    expect(targetSegment(label, none, table, classes[0], null)).toBe(2); // another object
    expect(targetSegment(label, none, table, classes[0], 1)).toBe(1); // the chosen object
    expect(freeSegment(Uint8Array.from({ length: 254 }, (_, i) => i + 1))).toBeNull();
  });
  it("joins areas of a stuff class only", () => {
    const table = { 1: 1, 2: 1, 3: 2, 4: 2 };
    expect([...mergeStuff(Uint8Array.from([1, 2, 3, 4]), table, classes)]).toEqual([1, 2, 3, 3]);
    expect([...classPixels(histogram(Uint8Array.from([1, 2, 3, 3])), table)]).toEqual([[1, 2], [2, 2]]);
  });
  it("shows two objects of a class in two colours", () => {
    expect(segmentColor(1, classes[0])).not.toBe(segmentColor(2, classes[0]));
    expect(segmentColor(9, classes[1])).toBe("#00ff00");
    expect(segmentColor(1, classes[0])).toMatch(/^#[0-9a-f]{6}$/);
  });
});

describe("frames with object masks", () => {
  const f = (frame: number, state: "confirmed" | "propagated"): MaskFrames["frames"][number] => ({ frame, state, objects: [1] });
  const rows = [f(0, "confirmed"), f(1, "propagated"), f(2, "propagated"), f(3, "confirmed"), f(7, "propagated")];
  it("joins neighbours of one state", () => {
    expect(spans(rows).map((s) => [s.state[0], s.from, s.to])).toEqual([["c", 0, 0], ["p", 1, 2], ["c", 3, 3], ["p", 7, 7]]);
  });
  it("finds the next frame to look at", () => {
    expect([nextOf(rows, "propagated", 2), nextOf(rows, "confirmed", 3), nextOf(rows, "confirmed", 3, -1)]).toEqual([7, null, 0]);
  });
  it("lists the objects of the video", () => {
    expect(objectList([1, 4], Uint8Array.from([0, 2]), 5)).toEqual([1, 2, 4, 5]);
    expect(objectColor(1)).toMatch(/^#[0-9a-f]{6}$/);
  });
});
