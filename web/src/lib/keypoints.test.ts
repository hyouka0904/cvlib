import { describe, expect, it } from "vitest";

import {
  acceptPoint, attrsOf, blankAttrs, clearPoint, editErrors, flipPairsByName, formatPairs, nextFree, parsePairs, pendingPoints,
  rejectPoint, resolveAll, setPoint, skeletonErrors, toggleVisibility, usable, type KpAttrs, type Skeleton,
} from "./keypoints";

const KITE: Skeleton = { keypoints: ["top", "left", "right", "bottom", "centre"], edges: [[0, 1], [0, 2]], flip_pairs: [[1, 2]] };

function predicted(): KpAttrs {
  const a = blankAttrs(5);
  a.keypoints = [10, 10, 2, 5, 20, 2, 15, 20, 2, 0, 0, 0, 10, 15, 2];
  a.kp_state = ["", "pending", "pending", "", "pending"];
  a.kp_conf = [null, 0.9, 0.2, null, 0.6];
  return a;
}

describe("keypoint instances", () => {
  it("pads short or missing attributes with unlabelled points", () => {
    const a = attrsOf({ attributes: { keypoints: [1, 2, 2] } }, 3);
    expect(a.keypoints).toEqual([1, 2, 2, 0, 0, 0, 0, 0, 0]);
    expect(a.kp_state).toEqual(["", "", ""]);
    expect(attrsOf({ attributes: {} }, 2).kp_conf).toEqual([null, null]);
  });

  it("places, moves and corrects points", () => {
    let a = setPoint(blankAttrs(5), 0, 3.14159, 2);
    expect(a.keypoints.slice(0, 3)).toEqual([3.142, 2, 2]);
    expect(a.kp_state[0]).toBe("");
    a = toggleVisibility(a, 0);
    a = setPoint(a, 0, 4, 4); // moving keeps the occluded visibility
    expect(a.keypoints.slice(0, 3)).toEqual([4, 4, 1]);
    const p = setPoint(predicted(), 1, 6, 21); // moving a prediction makes it a correction
    expect(p.kp_state[1]).toBe("manual");
    expect(toggleVisibility(predicted(), 4).kp_state[4]).toBe("manual");
    expect(toggleVisibility(predicted(), 3)).toEqual(predicted()); // unlabelled stays unlabelled
  });

  it("accepts and rejects predictions point by point; rejected points are skipped", () => {
    const a = predicted();
    expect(pendingPoints(a)).toBe(3);
    expect(acceptPoint(a, 1).kp_state[1]).toBe("");
    const r = rejectPoint(a, 2);
    expect(r.kp_state[2]).toBe("rejected");
    expect(r.keypoints.slice(6, 9)).toEqual([0, 0, 0]);
    expect(clearPoint(a, 0).kp_state[0]).toBe(""); // clearing a confirmed point is not a rejection
    expect(nextFree(r, 1)).toBe(3); // 2 is rejected
    const high = resolveAll(a, true, 0.5);
    expect(high.kp_state).toEqual(["", "", "pending", "", ""]);
    expect(resolveAll(a, false).kp_state).toEqual(["", "rejected", "rejected", "", "rejected"]);
  });

  it("counts an instance only with a confirmed point", () => {
    const a = blankAttrs(2);
    expect(usable(a)).toBe(false);
    a.keypoints = [1, 1, 2, 0, 0, 0];
    a.kp_state = ["pending", ""];
    expect(usable(a)).toBe(false);
    expect(usable(acceptPoint(a, 0))).toBe(true);
  });
});

describe("skeletons", () => {
  it("finds left / right pairs by name", () => {
    expect(flipPairsByName(["nose", "left_eye", "right_eye", "l_hand", "r_hand", "ear_left", "ear_right"]))
      .toEqual([[1, 2], [3, 4], [5, 6]]);
  });

  it("validates like the server", () => {
    expect(skeletonErrors(KITE)).toEqual([]);
    expect(skeletonErrors({ ...KITE, keypoints: ["a", "a"] })).toContain("keypoint names repeat: a");
    expect(skeletonErrors({ ...KITE, flip_pairs: [[1, 2], [2, 3]] }).join()).toMatch("two flip pairs");
    expect(skeletonErrors({ ...KITE, edges: [[0, 9]] }).join()).toMatch("outside");
  });

  it("names the edits that would break stored instances", () => {
    expect(editErrors(KITE, { ...KITE, keypoints: ["top", "right", "left", "bottom", "centre"] }))
      .toEqual(["'left' would move from #1 to #2", "'right' would move from #2 to #1"]);
    expect(editErrors(KITE, { ...KITE, keypoints: ["top", "left", "right"] })).toEqual(["bottom, centre would be removed"]);
    expect(editErrors(KITE, { ...KITE, keypoints: ["apex", "left", "right", "bottom", "centre", "tail"] })).toEqual([]);
  });

  it("parses pairs by name or 1-based number", () => {
    const r = parsePairs("top-left, 1-3\nleft – bottom; x-top", KITE.keypoints);
    expect(r.pairs).toEqual([[0, 1], [0, 2], [1, 3]]);
    expect(r.unknown).toEqual(["x"]);
    expect(formatPairs([[1, 2]], KITE.keypoints)).toBe("left-right");
  });

  it("parses names that contain the separator, and reports a pair it cannot read instead of dropping it", () => {
    const names = ["left-eye", "right-eye", "nose"];
    expect(parsePairs("left-eye-right-eye, nose - left-eye, 3-1", names)).toEqual({ pairs: [[0, 1], [2, 0], [2, 0]], unknown: [] });
    expect(parsePairs("left-eye-ear-x, nose", names)).toEqual({ pairs: [], unknown: ["left-eye-ear-x", "nose"] });
  });
});
