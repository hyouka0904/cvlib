import { describe, expect, it } from "vitest";

import type { TrackFrame } from "./api";
import { stepFrame, summarize, trackColor, TrackIndex } from "./tracking";

const rows: TrackFrame[] = [
  { f: 0, t: [[1, 0, 0, 10, 10, 0.9, 0, "t", 0]] },
  { f: 2, t: [[1, 2, 0, 12, 10, 0.7, 0, "t", 0], [2, 50, 50, 60, 70, 0.5, 2, "t", 1]] },
  { f: 4, t: [[1, 4, 0, 14, 10, 0.3, 0, "l", -1], [2, 52, 50, 62, 70, 0.6, 1, "t", 0]] },
  { f: 6, t: [[2, 54, 50, 64, 70, 0.4, 2, "t", 0], [3, 0, 0, 1, 1, 0.2, 0, "l", -1]] },
];

describe("tracking results", () => {
  it("summarises tracks: span, tracked and lost frames, main class", () => {
    expect(summarize(rows)).toEqual([
      { id: 1, cls: 0, start: 0, end: 2, frames: 2, lost: 1, score: 0.8 },
      { id: 2, cls: 2, start: 2, end: 6, frames: 3, lost: 0, score: 0.5 },
    ]); // track 3 was never matched: not listed
  });

  it("indexes frames and draws trails from tracked frames only", () => {
    const ix = new TrackIndex(rows);
    expect(ix.at(4)).toHaveLength(2);
    expect(ix.at(5)).toEqual([]);
    expect(ix.trail(1, 6, 100)).toEqual([[5, 10], [7, 10]]); // the lost frame 4 is not part of it
    expect(ix.trail(2, 6, 3)).toEqual([[57, 70], [59, 70]]); // frames 4 and 6
  });

  it("steps between processed frames", () => {
    const ix = new TrackIndex(rows);
    expect(stepFrame(ix.frames, 2, 1)).toBe(4);
    expect(stepFrame(ix.frames, 3, -1)).toBe(2);
    expect(stepFrame(ix.frames, 6, 1)).toBe(6);
    expect(stepFrame(ix.frames, 0, -1)).toBe(0);
  });

  it("gives every id a stable colour", () => {
    expect(trackColor(1)).toBe(trackColor(1));
    expect(trackColor(1)).not.toBe(trackColor(2));
    expect(trackColor(1)).toBe("hsl(47 100% 62%)");
  });
});
