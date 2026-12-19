import { describe, expect, it } from "vitest";

import {
  addNode, autoLayout, changeType, connect, connectionError, createsCycle, disconnect, emptySpec, freeId, groupIssues,
  parseSpec, removeNodes, renameNode, setParam, toYaml, type NodeType, type PSpec,
} from "./pipeline";

const T = (type: string, category: string, inputs: Record<string, string>, outputs: Record<string, string>, props: string[] = [], is_video = false): NodeType => ({
  type, category, label: type, description: "", is_video, needs_video: false, one_of_inputs: [],
  schema: { properties: Object.fromEntries(props.map((p) => [p, { type: "number" }])) },
  inputs: Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, { type: v, required: true, description: "" }])), outputs,
});
const TYPES = [
  T("video_input", "input", {}, { frame: "VideoFrame" }, ["start"], true),
  T("detection_model", "model", { image: "Image" }, { detections: "Detections" }, ["conf"]),
  T("instance_seg_model", "model", { image: "Image" }, { detections: "InstanceMasks" }, ["conf"]),
  T("bytetrack", "tracker", { detections: "Detections" }, { tracks: "Tracks" }, ["track_thresh", "track_buffer"]),
  T("sort", "tracker", { detections: "Detections" }, { tracks: "Tracks" }, ["max_age"]),
  T("mot_output", "output", { tracks: "Tracks" }, {}),
];
const BY = new Map(TYPES.map((t) => [t.type, t]));
const ACCEPTS = { Image: ["Image", "VideoFrame"], Detections: ["Detections", "InstanceMasks"], Tracks: ["Tracks"], VideoFrame: ["VideoFrame"] };

function chain(): PSpec {
  let s = emptySpec("p");
  for (const t of ["video_input", "detection_model", "bytetrack", "mot_output"]) s = addNode(s, BY.get(t)!, [0, 0])[0];
  s = connect(s, "video", "frame", "detector", "image");
  s = connect(s, "detector", "detections", "tracker", "detections");
  return connect(s, "tracker", "tracks", "mot_output", "tracks");
}

describe("pipeline editing", () => {
  it("names new nodes by role and keeps ids unique", () => {
    const s = chain();
    expect(Object.keys(s.nodes)).toEqual(["video", "detector", "tracker", "mot_output"]);
    expect(freeId(s, "tracker")).toBe("tracker_2");
    expect(addNode(s, BY.get("sort")!, [1, 2])[1]).toBe("tracker_2");
    expect(() => addNode(s, BY.get("sort")!, [0, 0], "video")).toThrow();
  });

  it("checks port types and cycles before connecting", () => {
    const s = chain();
    expect(connectionError(s, BY, ACCEPTS, "video", "frame", "tracker", "detections")).toMatch(/Detections, not VideoFrame/);
    expect(connectionError(s, BY, ACCEPTS, "video", "frame", "detector", "image")).toBeNull(); // a frame is an image
    const seg = addNode(s, BY.get("instance_seg_model")!, [0, 0])[0];
    expect(connectionError(seg, BY, ACCEPTS, "segmenter", "detections", "tracker", "detections")).toBeNull(); // masks are detections
    expect(createsCycle(s, "tracker", "detector")).toBe(true);
    expect(connectionError(s, BY, ACCEPTS, "tracker", "tracks", "detector", "image")).not.toBeNull();
  });

  it("renames, removes and disconnects without dangling references", () => {
    let s = renameNode(chain(), "detector", "det");
    expect(s.nodes.tracker.inputs).toEqual({ detections: "det.detections" });
    expect(() => renameNode(s, "det", "video")).toThrow();
    expect(() => renameNode(s, "det", "1bad")).toThrow();
    s = removeNodes(s, ["det"]);
    expect(s.nodes.tracker.inputs).toEqual({});
    expect(disconnect(s, "mot_output", "tracks").nodes.mot_output.inputs).toEqual({});
  });

  it("switching the tracker type drops parameters the new type does not have", () => {
    let s = setParam(chain(), "tracker", "track_thresh", 0.6);
    s = setParam(s, "tracker", "track_buffer", 60);
    expect(setParam(s, "tracker", "track_buffer", undefined).nodes.tracker.params).toEqual({ track_thresh: 0.6 });
    const sorted = changeType(s, "tracker", BY.get("sort")!);
    expect(sorted.nodes.tracker).toMatchObject({ type: "sort", params: {}, inputs: { detections: "detector.detections" } });
    expect(s.nodes.tracker.type).toBe("bytetrack"); // not mutated
  });

  it("round-trips YAML and lays out nodes without positions", () => {
    const bare = chain();
    for (const n of Object.values(bare.nodes)) delete n.position;
    const s = autoLayout(bare);
    expect(s.nodes.video.position).toEqual([0, 0]);
    expect(s.nodes.mot_output.position).toEqual([780, 0]);
    expect(parseSpec(toYaml(s))).toEqual(s);
    expect(() => parseSpec("- a")).toThrow();
    expect(() => parseSpec("nodes: {a: {params: {}}}")).toThrow(/type/);
    expect(() => parseSpec("version: two")).toThrow(/version/);
    expect(() => parseSpec("nodes: {a: {type: sort, inputs: abc}}")).toThrow(/inputs/);
    expect(() => parseSpec("nodes: {a: {type: sort, inputs: {detections: 3}}}")).toThrow(/inputs/);
    expect(() => parseSpec("nodes: {a: {type: sort, params: [1]}}")).toThrow(/params/);
    for (const bad of ["here", "[1]", "[1, x]", "[.nan, 2]"])
      expect(parseSpec(`nodes: {a: {type: sort, position: ${bad}}}`).nodes.a).toEqual({ type: "sort" });
    expect(parseSpec("nodes: {a: {type: sort, position: [3, 4]}}").nodes.a.position).toEqual([3, 4]);
  });

  it("groups validation issues by node", () => {
    const { byNode, global } = groupIssues([
      { level: "error", message: "x", node: "tracker", field: null },
      { level: "error", message: "no output", node: null, field: null },
      { level: "warning", message: "gone", node: "removed", field: null },
    ], chain());
    expect(byNode.get("tracker")).toHaveLength(1);
    expect(global.map((i) => i.message)).toEqual(["no output", "gone"]);
  });
});
