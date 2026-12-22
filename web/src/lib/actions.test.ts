import { describe, expect, it } from "vitest";

import { actionTags, classColor, segmentAt, timeRange, trackingLink, trainJobsOf, type ActionSegment, type ActionTrack } from "./actions";
import { TrackIndex, drawFrame } from "./tracking";

const seg = (a: number, b: number, action: string | null): ActionSegment =>
  ({ start_frame: a, end_frame: b, start_time: a / 10, end_time: (b + 1) / 10, class: 0, action, score: 0.9, reason: action ? null : "low_score", candidate: null, candidate_score: null });
const track = (id: number, segments: ActionSegment[]): ActionTrack => ({ video: "v.mp4", sequence: "v", track_id: id, fps: 10, first_frame: 0, last_frame: 19, segments });
const tracks = [track(1, [seg(0, 9, "wave"), seg(10, 19, null)]), track(2, [seg(0, 19, "sit")]), track(3, [seg(15, 19, "sit")])];

describe("action segments", () => {
  it("include both of their frames", () => {
    expect(segmentAt(tracks[0].segments, 9)?.action).toBe("wave");
    expect(segmentAt(tracks[0].segments, 10)?.action).toBeNull();
    expect(segmentAt(tracks[2].segments, 14)).toBeUndefined();
    expect(timeRange({ start_frame: 10, end_frame: 19 }, 10)).toBe("1.00–2.00 s");
  });
  it("give each track its own action on the same frame", () => {
    expect([...actionTags(tracks, 5, "unknown")]).toEqual([[1, "wave"], [2, "sit"]]);
    expect([...actionTags(tracks, 15, "unknown")]).toEqual([[1, "unknown"], [2, "sit"], [3, "sit"]]);
    expect(actionTags(undefined, 0, "unknown").size).toBe(0);
  });
  it("are written next to their track's box", () => {
    const texts: string[] = [];
    const ctx = new Proxy({}, { get: (_, k) => (k === "measureText" ? () => ({ width: 10 }) : k === "fillText" ? (s: string) => texts.push(s) : () => undefined), set: () => true }) as CanvasRenderingContext2D;
    const index = new TrackIndex([{ f: 5, t: [[1, 0, 0, 9, 9, 0.9, 0, "t", 0], [2, 20, 0, 29, 9, 0.9, 0, "t", 1]] }]);
    drawFrame(ctx, index, 5, 1, { ids: true, scores: false, trails: false, trailLength: 2, lost: false, gt: false, highlight: new Set(), highlightGt: new Set(), tags: actionTags(tracks, 5, "unknown") });
    expect(texts).toEqual(["#1 wave", "#2 sit"]);
  });
  it("link to a track and range of the pose job's video", () => {
    const u = new URL(trackingLink(7, { sequence: "a b", track: 3, start: 10, end: 19 }), "http://x");
    expect(u.pathname).toBe("/tracking/7");
    expect(Object.fromEntries(u.searchParams)).toEqual({ seq: "a b", track: "3", frame: "10", start: "10", end: "19" });
    expect(trackingLink(7, { sequence: "v", actions: 9 })).toBe("/tracking/7?seq=v&actions=9");
  });
  it("take the project's class colour, else one per class", () => {
    expect(classColor("sit", ["wave", "sit"], [{ id: 1, name: "sit", color: "#123456", attributes: [] }])).toBe("#123456");
    expect(classColor("sit", ["wave", "sit"])).not.toBe(classColor("wave", ["wave", "sit"]));
  });
  it("only offers trainings of action models", () => {
    const job = (id: number, recipe_id: string, kind = "train") => ({ id, recipe_id, kind }) as never;
    const recipes = [{ id: "a", task: "action" }, { id: "k", task: "keypoint" }, { id: "d" }] as never;
    expect(trainJobsOf([job(1, "a"), job(2, "k"), job(3, "d"), job(4, "a", "eval"), job(5, "mine")], recipes, "action").map((j) => j.id)).toEqual([1, 5]);
  });
});
