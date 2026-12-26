import { describe, expect, it } from "vitest";

import type { Ann } from "./annotate";
import { acceptCuts, addCut, canFinish, cutsOf, labelCut, moveCut, nextEdge, rejectCuts, removeCut } from "./cuts";

const cut = (a: number, b: number, label = 1, status: Ann["status"] = "accepted"): Ann =>
  ({ shape_type: "tag", geometry: [a, b], label_id: label, attributes: {}, source: "manual", status, confidence: null, flag: "" });
const whole: Ann = { ...cut(0, 0), geometry: [] };
const spans = (anns: Ann[]) => cutsOf(anns).map((c) => c.geometry);

describe("segments of a video", () => {
  it("adds one in either direction and replaces the class of the whole video and suggestions under it", () => {
    const res = addCut([whole, cut(5, 12, 2, "pending"), cut(30, 40)], 20, 10, 3);
    expect("anns" in res && spans(res.anns)).toEqual([[10, 20], [30, 40]]);
    expect("anns" in res && res.anns.length).toBe(2);
  });
  it("does not go over a labelled one", () => {
    const res = addCut([cut(30, 40)], 10, 30, 3);
    expect("inTheWay" in res && res.inTheWay.geometry).toEqual([30, 40]);
  });
  it("moves an end only up to the neighbours and never past the other end", () => {
    const anns = [cut(0, 9), cut(20, 30), cut(40, 50)];
    expect(spans(moveCut(anns, 20, 0, 3))[1]).toEqual([10, 30]);
    expect(spans(moveCut(anns, 20, 1, 99))[1]).toEqual([20, 39]);
    expect(spans(moveCut(anns, 20, 1, 5))[1]).toEqual([20, 20]);
    expect(moveCut(anns, 21, 1, 5)).toBe(anns);
  });
  it("accepts, corrects and rejects suggestions", () => {
    const anns = [{ ...cut(0, 9, 1, "pending"), source: "model", confidence: 0.7 }, { ...cut(10, 19, 2, "pending"), source: "model", confidence: 0.6 }];
    expect(labelCut(anns, 0, 1)[0]).toMatchObject({ status: "accepted", source: "model", confidence: 0.7 });
    expect(labelCut(anns, 0, 2)[0]).toMatchObject({ status: "accepted", source: "manual", confidence: null, label_id: 2 });
    expect(acceptCuts(anns).every((a) => a.status === "accepted")).toBe(true);
    expect(rejectCuts([...anns, cut(30, 40)])).toHaveLength(1);
    expect(spans(removeCut(anns, 10))).toEqual([[0, 9]]);
  });
  it("finishes a file with one class or with segments, and finds their ends", () => {
    expect([canFinish([], [{ id: 1 }]), canFinish([whole], [{ id: 1 }]), canFinish([cut(1, 2), cut(3, 4, 2)], [{ id: 1 }])]).toEqual([false, true, true]);
    const anns = [cut(5, 9), cut(20, 30)];
    expect([nextEdge(anns, 5, 1), nextEdge(anns, 20, -1), nextEdge(anns, 30, 1)]).toEqual([9, 9, undefined]);
  });
});
