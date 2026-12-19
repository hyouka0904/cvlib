import { describe, expect, it } from "vitest";

import type { Ann } from "./annotate";
import { coverage, deleteRange, keyAt, mergeTracks, overlap, reviewTrack, setTrackId, shapesAt, splitTrack, swapFrom, TrackConflict, trackTrail } from "./video";

const key = (track: number, frame: number, x: number, extra: Partial<Ann> = {}): Ann => ({
  shape_type: "bbox", geometry: [x, 0, 10, 10], label_id: 1, attributes: {}, source: "manual", status: "accepted",
  confidence: null, flag: "", track_id: track, frame, ...extra,
});
const end = (track: number, frame: number) => key(track, frame, 0, { attributes: { _outside: true } });
/** track id -> x of its box on each frame 0..n-1 (null: not visible) */
function picture(anns: Ann[], n: number): Record<number, (number | null)[]> {
  const out: Record<number, (number | null)[]> = {};
  for (let f = 0; f < n; f++) {
    for (const s of shapesAt(anns, f)) (out[s.ann.track_id!] ??= Array(n).fill(null))[f] = s.ann.geometry[0];
  }
  for (const v of Object.values(out)) v.length = n;
  return out;
}

describe("track editing", () => {
  // track 1 moves right on frames 0..10 then ends; track 2 appears at 12
  const two: Ann[] = [key(1, 0, 0), key(1, 10, 100), end(1, 11), key(2, 12, 120, { source: "tracker", status: "pending" }), key(2, 20, 200, { source: "tracker", status: "pending" }), end(2, 21)];

  it("merges tracks that never share a frame, and refuses when they do", () => {
    const merged = mergeTracks(two, 1, 2);
    const p = picture(merged, 24);
    expect(Object.keys(p)).toEqual(["1"]);
    expect(p[1].slice(9, 14)).toEqual([90, 100, null, 120, 130]); // the gap stays a gap
    expect(merged.filter((a) => a.track_id === 1 && a.status === "pending")).toHaveLength(2); // review states kept
    const crossing = [...two, key(3, 5, 50), end(3, 13)];
    expect(overlap(crossing, 1, 3)).toEqual([5, 6, 7, 8, 9, 10]);
    expect(() => mergeTracks(crossing, 1, 3)).toThrow(TrackConflict);
    expect(() => setTrackId(crossing, 3, 2)).toThrow(/12/); // an id in use means a merge: track 2 is on frame 12
  });

  it("an end marker on a frame the other track covers does not hide it after a merge", () => {
    const touching = [key(1, 0, 0), end(1, 5), key(2, 5, 50), end(2, 8)];
    const p = picture(mergeTracks(touching, 1, 2), 9);
    expect(p[1]).toEqual([0, 0, 0, 0, 0, 50, 50, 50, null]);
  });

  it("renames to a free id", () => {
    expect(new Set(setTrackId(two, 2, 7).map((a) => a.track_id))).toEqual(new Set([1, 7]));
    expect(() => setTrackId(two, 2, 0)).toThrow();
  });

  it("splits a track without moving any box", () => {
    const before = picture(two, 22);
    const split = splitTrack(two, 1, 4, 9);
    const p = picture(split, 22);
    expect(p[1].slice(0, 5)).toEqual([0, 10, 20, 30, null]);
    expect(p[9].slice(3, 12)).toEqual([null, 40, 50, 60, 70, 80, 90, 100, null]);
    expect(p[2]).toEqual(before[2]);
  });

  it("deletes a frame range and keeps the rest exactly", () => {
    const p = picture(deleteRange(two, 1, 3, 5), 12);
    expect(p[1]).toEqual([0, 10, 20, null, null, null, 60, 70, 80, 90, 100, null]);
    expect(picture(deleteRange(two, 1, 0, 10), 12)[1]).toBeUndefined();
  });

  it("fixes an ID switch: from a frame on two tracks trade ids", () => {
    const a = [key(1, 0, 0), key(1, 10, 100), key(2, 0, 200), key(2, 10, 300)];
    const before = picture(a, 11);
    const p = picture(swapFrom(a, 1, 2, 6), 11);
    expect(p[1]).toEqual([...before[1].slice(0, 6), ...before[2].slice(6)]);
    expect(p[2]).toEqual([...before[2].slice(0, 6), ...before[1].slice(6)]);
  });

  it("swaps ids with a track that has ended or is in a gap without leaving a box behind", () => {
    const n = 30;
    const col = (p: Record<number, (number | null)[]>, t: number) => p[t] ?? Array(n).fill(null);
    // track 1 runs the whole time; track 2 ends at 10 (gone), or is gone from 10 and back at 20 (gap)
    const ended = [key(1, 0, 0), key(1, 29, 290), key(2, 0, 500), end(2, 10)];
    const gap = [...ended, key(2, 20, 700), key(2, 29, 790)];
    for (const anns of [ended, gap]) {
      const before = picture(anns, n);
      const after = picture(swapFrom(anns, 1, 2, 15), n);
      expect(col(after, 1)).toEqual([...col(before, 1).slice(0, 15), ...col(before, 2).slice(15)]);
      expect(col(after, 2)).toEqual([...col(before, 2).slice(0, 15), ...col(before, 1).slice(15)]);
    }
  });

  it("accepts or rejects only the pending part of a track", () => {
    const mixed = [...two, key(2, 15, 150)]; // a manual correction inside a pending track
    // the manual box stays, with the end marker that ends it
    expect(reviewTrack(mixed, 2, false).filter((a) => a.track_id === 2)).toEqual([end(2, 21), key(2, 15, 150)]);
    expect(reviewTrack(mixed, 2, true).every((a) => a.status === "accepted")).toBe(true);
    expect(reviewTrack(two, 2, false).some((a) => a.track_id === 2)).toBe(false); // no orphan end marker
  });

  it("pins interpolated keys with the review state of the key before", () => {
    expect(keyAt(two, 2, 16)).toMatchObject({ geometry: [160, 0, 10, 10], status: "pending", source: "tracker" });
    expect(keyAt(two, 1, 11)).toBeNull();
    expect([...coverage(two, 1)]).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  });

  it("draws trails from keyframes over a window, broken at gaps", () => {
    expect(trackTrail(two, 1, 4, 100)).toEqual([[5, 10], [45, 10]]);
    expect(trackTrail(two, 1, 10, 4)).toEqual([[65, 10], [105, 10]]);
    const merged = mergeTracks(two, 1, 2);
    expect(trackTrail(merged, 1, 14, 100)).toEqual([[125, 10], [145, 10]]); // the gap at 11 starts it over
  });
});
