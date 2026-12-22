import { describe, expect, it } from "vitest";

import type { Ann } from "./annotate";
import { coverage, endTrack, flagFrames, keyFrames, nextFlag, nextTrackId, relabelTrack, removeKey, removeTrack, setKey, shapesAt, trackSpans } from "./video";

const key = (track: number, frame: number, x: number, extra: Partial<Ann> = {}): Ann => ({
  shape_type: "bbox", geometry: [x, 0, 10, 10], label_id: 1, attributes: {}, source: "manual", status: "accepted",
  confidence: null, flag: "", track_id: track, frame, ...extra,
});

describe("video tracks", () => {
  // same cases as tests/test_annotate_video.py, so the GUI and the exports agree
  const anns: Ann[] = [key(1, 10, 20), key(1, 0, 0), key(1, 20, 0, { attributes: { _outside: true } }), key(1, 25, 5),
    { ...key(0, 3, 1), track_id: null }];

  it("interpolates, holds and ends tracks like the backend", () => {
    expect(shapesAt(anns, 5)[0].ann.geometry).toEqual([10, 0, 10, 10]);
    expect(shapesAt(anns, 5)[0]).toMatchObject({ index: -1, key: "t:1" });
    expect(shapesAt(anns, 10)[0].index).toBe(0);
    expect(shapesAt(anns, 15)[0].ann.geometry).toEqual([20, 0, 10, 10]);
    expect(shapesAt(anns, 22)).toEqual([]);
    expect(shapesAt(anns, 99)[0].ann.geometry).toEqual([5, 0, 10, 10]);
    expect(shapesAt(anns, 3).map((s) => s.key)).toEqual(["i:4", "t:1"]);
  });

  it("edits keyframes", () => {
    const at7 = shapesAt(anns, 7)[0].ann;
    const moved = setKey(anns, 1, 7, { geometry: [1, 1, 5, 5] }, at7);
    expect(moved).toHaveLength(6);
    expect(moved[5]).toMatchObject({ frame: 7, track_id: 1, source: "manual", geometry: [1, 1, 5, 5] });
    expect(setKey(moved, 1, 7, { geometry: [2, 2, 5, 5] })).toHaveLength(6);
    expect(shapesAt(endTrack(anns, 1, 4, shapesAt(anns, 4)[0].ann), 6)).toHaveLength(0);
    expect(removeKey(anns, 1, 10).filter((a) => a.track_id === 1)).toHaveLength(3);
    expect(removeTrack(anns, 1)).toHaveLength(1);
    expect(relabelTrack(anns, 1, 2).filter((a) => a.label_id === 2)).toHaveLength(4);
    expect(nextTrackId(anns)).toBe(2);
  });

  it("describes a track for the timeline", () => {
    expect(trackSpans(anns, 1, 30)).toEqual({ keys: [0, 10, 20, 25], spans: [[0, 20], [25, 30]], outs: [20] });
    expect(keyFrames(anns)).toEqual([0, 3, 10, 20, 25]);
    expect(keyFrames(anns, 1)).toEqual([0, 10, 20, 25]);
  });
});

describe("error flags", () => {
  it("keeps a flag on its keyframe, not on the frames interpolated from it", () => {
    const anns = [key(1, 0, 0, { flag: "fn" }), key(1, 10, 10)];
    expect(shapesAt(anns, 0)[0].ann.flag).toBe("fn");
    expect(shapesAt(anns, 5)[0].ann.flag).toBe("");
  });
  it("lists flagged frames and wraps to the first", () => {
    const anns = [key(1, 0, 0), key(1, 20, 0, { flag: "fn" }), key(2, 5, 0, { flag: "fp" }), key(2, 20, 0, { flag: "fp" })];
    expect(flagFrames(anns)).toEqual([5, 20]);
    expect(nextFlag(anns, 0)).toBe(5);
    expect(nextFlag(anns, 5)).toBe(20);
    expect(nextFlag(anns, 20)).toBe(5);
    expect(nextFlag([key(1, 0, 0)], 0)).toBeNull();
  });
});

describe("coverage", () => {
  it("lists frames in order, so a long track's ends are its first and last entry", () => {
    const key = (frame: number) => ({ shape_type: "bbox", geometry: [0, 0, 5, 5], label_id: 1, attributes: {}, status: "accepted", source: "manual", track_id: 1, frame }) as unknown as Ann;
    const cover = [...coverage([key(200000), key(3)], 1)]; // too many frames to spread into Math.min
    expect([cover[0], cover[cover.length - 1], cover.length]).toEqual([3, 200000, 199998]);
  });
});
