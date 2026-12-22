import { describe, expect, it } from "vitest";

import { filterSamples } from "../components/ClassificationReport";
import { imageFor, imageOutputs, parseJsonl } from "../components/ImageResults";
import { chooseClass, classReady, imageClass, rejectPendingClass, type Ann } from "./annotate";
import type { ClassificationReport, TrackingInfo } from "./api";
import { addNode, connect, emptySpec, type NodeType } from "./pipeline";

const tag = (label_id: number, status: "accepted" | "pending", source = "manual", confidence: number | null = null): Ann =>
  ({ shape_type: "tag", geometry: [], label_id, attributes: {}, flag: "", source, status, confidence }) as Ann;

describe("image classes", () => {
  it("ignores tags of removed classes and needs exactly one class to finish", () => {
    const classes = [{ id: 1 }, { id: 2 }];
    const anns = [tag(1, "accepted"), tag(9, "accepted"), tag(9, "pending", "model", 0.9)];
    expect(imageClass(anns, classes).accepted.map((a) => a.label_id)).toEqual([1]);
    expect(imageClass(anns, classes).pending).toEqual([]);
    expect(classReady(anns, classes)).toBe(true);
    expect(classReady(anns)).toBe(false); // without the class list both tags count
    expect(classReady([], classes)).toBe(false);
  });
  it("splits accepted and pending tags", () => {
    const { accepted, pending } = imageClass([tag(1, "accepted"), tag(2, "pending", "model:x", 0.8)]);
    expect(accepted.map((a) => a.label_id)).toEqual([1]);
    expect(pending.map((a) => a.label_id)).toEqual([2]);
  });
  it("accepting the suggestion keeps its source and confidence", () => {
    const out = chooseClass([tag(2, "pending", "model:x", 0.8)], 2);
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({ label_id: 2, status: "accepted", source: "model:x", confidence: 0.8 });
  });
  it("changing the class replaces every tag with one manual class", () => {
    const out = chooseClass([tag(2, "pending", "model:x", 0.8), tag(1, "accepted")], 3);
    expect(out).toEqual([expect.objectContaining({ label_id: 3, status: "accepted", source: "manual", confidence: null })]);
  });
  it("rejecting drops only pending tags", () => {
    expect(rejectPendingClass([tag(1, "accepted"), tag(2, "pending")]).map((a) => a.label_id)).toEqual([1]);
  });
});

const report = {
  predictions: [
    { index: 0, true: 0, pred: 0, score: 0.9, true_score: 0.9, top: [] },
    { index: 1, true: 0, pred: 1, score: 0.6, true_score: 0.3, top: [] },
    { index: 2, true: 1, pred: 0, score: 0.95, true_score: 0.02, top: [] },
    { index: 3, true: 0, pred: 1, score: 0.7, true_score: 0.2, top: [] },
  ],
} as unknown as ClassificationReport;

describe("filterSamples", () => {
  it("lists misclassified images, most confident first", () => {
    expect(filterSamples(report, { kind: "wrong" }).map((p) => p.index)).toEqual([2, 3, 1]);
  });
  it("lists one confusion cell", () => {
    expect(filterSamples(report, { kind: "cell", true: 0, pred: 1 }).map((p) => p.index)).toEqual([3, 1]);
    expect(filterSamples(report, { kind: "cell", true: 0, pred: 0 }).map((p) => p.index)).toEqual([0]);
  });
});

describe("image pipeline results", () => {
  it("parses JSON lines and matches saved images by source name", () => {
    const recs = parseJsonl('{"sequence":"images","frame":0,"source":"/d/a.jpg","objects":[]}\n\n{"sequence":"images","frame":1,"source":"/d/b.png","classification":null}\n');
    expect(recs).toHaveLength(2);
    expect(imageFor(recs[1], ["images/a.jpg", "images/b.jpg"])).toBe("images/b.jpg");
    expect(imageFor(recs[0], ["images/c.jpg"])).toBeNull();
  });
  it("tells apart images that share a file name by their position", () => {
    const recs = parseJsonl('{"sequence":"a","frame":0,"source":"/x/a.jpg"}\n{"sequence":"a","frame":0,"source":"/y/a.jpg"}');
    const files = ["images/a.jpg", "images/a-2.jpg"];
    expect(imageFor(recs[1], files, 1, recs.length)).toBe("images/a-2.jpg");
    expect(imageFor(recs[0], files, 0, recs.length)).toBe("images/a.jpg");
  });
  it("finds the JSON and image outputs of a run", () => {
    const info = {
      outputs: { json: { type: "json_output", file: "results.jsonl" }, imgs: { type: "image_output", files: ["images/a.jpg"] }, mot: { type: "mot_output", files: { s: "s.txt" } } },
      pipeline: { version: 1, name: "p", nodes: { json: { type: "json_output", inputs: { classifications: "cls.classifications" } }, imgs: { type: "image_output" }, mot: { type: "mot_output" } } },
    } as unknown as TrackingInfo;
    expect(imageOutputs(info)).toEqual({ json: ["results.jsonl"], images: ["images/a.jpg"] });
  });
});

describe("exclusive inputs", () => {
  const cls: NodeType = {
    type: "classification_model", category: "model", label: "", description: "", is_video: false, needs_video: false, one_of_inputs: [],
    exclusive_inputs: ["image", "crops"], schema: {},
    inputs: { image: { type: "Image", required: false, description: "" }, crops: { type: "Crops", required: false, description: "" } },
    outputs: { classifications: "Classifications" },
  };
  it("names a classifier node 'classifier'", () => {
    expect(addNode(emptySpec(), cls, [0, 0])[1]).toBe("classifier");
  });
  it("connecting crops drops the image input", () => {
    let [s] = addNode(emptySpec(), cls, [0, 0], "c");
    s = connect(s, "img", "image", "c", "image", cls.exclusive_inputs);
    s = connect(s, "crop", "crops", "c", "crops", cls.exclusive_inputs);
    expect(s.nodes.c.inputs).toEqual({ crops: "crop.crops" });
  });
});
