import { describe, expect, it } from "vitest";

import type { PoseRow, TrackFrame } from "./api";
import { drawPoses, processedFrame, stepFrame, summarize, trackAt, trackColor, TrackIndex } from "./tracking";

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

  it("shows the processed frame from a requested one on", () => {
    expect([0, 3, 4, 5, 6, 99].map((f) => processedFrame([3, 6, 9], f))).toEqual([3, 3, 6, 6, 6, 9]);
    expect(processedFrame([], 7)).toBe(7); // not loaded yet
  });

  it("gives every id a stable colour", () => {
    expect(trackColor(1)).toBe(trackColor(1));
    expect(trackColor(1)).not.toBe(trackColor(2));
    expect(trackColor(1)).toBe("hsl(47 100% 62%)");
  });
});

/** A 2D context that records what is drawn: line segments and filled points with their colour. */
function recorder() {
  const lines: [number, number, number, number, string][] = [];
  const points: [number, number, string][] = [];
  let path: [number, number][] = [];
  const ctx = {
    strokeStyle: "", fillStyle: "", lineWidth: 1, globalAlpha: 1,
    beginPath: () => { path = []; },
    moveTo: (x: number, y: number) => { path = [[x, y]]; },
    lineTo: (x: number, y: number) => { path.push([x, y]); },
    stroke: () => { if (path.length === 2) lines.push([path[0][0], path[0][1], path[1][0], path[1][1], ctx.strokeStyle]); },
    arc: (x: number, y: number) => { path = [[x, y]]; },
    fill: () => { points.push([path[0][0], path[0][1], ctx.fillStyle]); },
  };
  return { ctx: ctx as unknown as CanvasRenderingContext2D, lines, points };
}

describe("pose drawing", () => {
  const rows: PoseRow[] = [
    [4, "tracked", [10, 10, 0.9, 20, 30, 0.8, 40, 40, 0.1], null],
    [7, "lost", null, "no_detection"],
  ];
  it("draws each skeleton in its track's colour, scaled, leaving out low-confidence points and lost tracks", () => {
    const r = recorder();
    drawPoses(r.ctx, rows, 2, { edges: [[0, 1], [1, 2]], minScore: 0.3, highlight: new Set(), points: true });
    expect(r.lines).toEqual([[20, 20, 40, 60, trackColor(4)]]); // the edge to the 0.1 point is not drawn
    expect(r.points.map(([x, y]) => [x, y])).toEqual([[20, 20], [40, 60]]);
    expect(r.points.every(([, , c]) => c === trackColor(4))).toBe(true);
    const all = recorder();
    drawPoses(all.ctx, rows, 1, { edges: [[0, 1], [1, 2]], minScore: 0, highlight: new Set(), points: false });
    expect(all.lines).toHaveLength(2);
    expect(all.points).toHaveLength(0);
  });

  it("picks the smallest tracked box under the pointer", () => {
    const ix = new TrackIndex([{ f: 3, t: [[1, 0, 0, 100, 100, 0.9, 0, "t", 0], [2, 10, 10, 30, 30, 0.8, 0, "t", 1], [5, 12, 12, 20, 20, 0.5, 0, "l", -1]] }]);
    expect(trackAt(ix, 3, 15, 15)).toBe(2);
    expect(trackAt(ix, 3, 15, 15, true)).toBe(5); // lost tracks only when they are shown
    expect(trackAt(ix, 3, 80, 80)).toBe(1);
    expect(trackAt(ix, 3, 150, 15)).toBeNull();
    expect(trackAt(ix, 4, 15, 15)).toBeNull();
  });
});
