import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import {
  addNode, autoLayout, connect, createsCycle, disconnect, moveInput, parseDoc, removeNodes, renameNode, toYaml, uniqueId,
} from "./graph";

const SRC = `
name: tiny
task: detect
scale: {depth: 0.33, width: 0.25}
description: a test graph
inputs:
  - {id: image, channels: 3}
nodes:
  - {id: stem, type: Conv, in: [image], args: {c2: 16, k: 3, s: 2}, group: backbone}
  - {id: c2, type: Conv, inputs: [stem], args: {c2: 32}, group: backbone}
  - {id: cat, type: Concat, in: [stem, c2], group: neck}
outputs: [cat]
`;

describe("graph document", () => {
  it("parses in/inputs and keeps unknown keys", () => {
    const d = parseDoc(SRC);
    expect(d.nodes.map((n) => n.in)).toEqual([["image"], ["stem"], ["stem", "c2"]]);
    expect(d.description).toBe("a test graph");
    expect(d.layout).toEqual({});
  });

  it("round-trips through toYaml with one line per node and a layout", () => {
    const d = { ...parseDoc(SRC), layout: { stem: [10.4, 20.6] as [number, number], ghost: [1, 1] as [number, number] } };
    const text = toYaml(d);
    expect(text.split("\n").filter((l) => /^  - \{id: \w+, type:/.test(l))).toHaveLength(3);
    expect(text).toContain("# ");
    const back = parseDoc(text);
    expect(back.nodes).toEqual(d.nodes);
    expect(back.scale).toEqual({ depth: 0.33, width: 0.25 });
    expect(back.description).toBe("a test graph");
    expect(back.layout).toEqual({ stem: [10, 21] }); // rounded, unknown ids dropped
    expect((parse(text) as { nodes: unknown[] }).nodes).toHaveLength(3);
  });

  it("rejects documents without nodes", () => {
    expect(() => parseDoc("name: x")).toThrow();
    expect(() => parseDoc("- 1")).toThrow();
  });
});

describe("graph edits", () => {
  const d = parseDoc(SRC);

  it("makes unique, valid ids", () => {
    expect(uniqueId(d, "stem")).toBe("stem_1");
    expect(uniqueId(d, "3x-conv")).toBe("_3x_conv");
    const [d2, id] = addNode(d, "CSPLayer", "neck", [5, 6], ["cat"]);
    expect(id).toBe("csp_layer");
    expect(d2.nodes.at(-1)).toMatchObject({ id, in: ["cat"], group: "neck" });
    expect(d2.layout[id]).toEqual([5, 6]);
  });

  it("renames everywhere and refuses clashes", () => {
    const d2 = renameNode({ ...d, layout: { stem: [1, 2] } }, "stem", "first");
    expect(d2.nodes[1].in).toEqual(["first"]);
    expect(d2.nodes[2].in).toEqual(["first", "c2"]);
    expect(d2.layout).toEqual({ first: [1, 2] });
    expect(renameNode(d, "cat", "out").outputs).toEqual(["out"]);
    expect(() => renameNode(d, "stem", "c2")).toThrow();
    expect(() => renameNode(d, "stem", "1x")).toThrow();
  });

  it("removes nodes with their edges and outputs", () => {
    const d2 = removeNodes(d, ["c2", "cat"]);
    expect(d2.nodes.map((n) => n.id)).toEqual(["stem"]);
    expect(d2.outputs).toEqual([]);
    expect(removeNodes(d, ["stem"]).nodes.find((n) => n.id === "cat")!.in).toEqual(["c2"]);
  });

  it("connects, replaces, disconnects and reorders inputs", () => {
    expect(connect(d, "image", "cat", null).nodes[2].in).toEqual(["stem", "c2", "image"]);
    expect(connect(d, "image", "cat", 1).nodes[2].in).toEqual(["stem", "image"]);
    expect(connect(d, "cat", "cat", null)).toBe(d);
    expect(disconnect(d, "cat", 0).nodes[2].in).toEqual(["c2"]);
    expect(moveInput(d, "cat", 0, 1).nodes[2].in).toEqual(["c2", "stem"]);
    expect(moveInput(d, "cat", 1, 1).nodes[2].in).toEqual(["stem", "c2"]);
  });

  it("detects cycles", () => {
    expect(createsCycle(d, "cat", "stem")).toBe(true);
    expect(createsCycle(d, "c2", "stem")).toBe(true);
    expect(createsCycle(d, "image", "cat")).toBe(false);
    expect(createsCycle(d, "stem", "cat")).toBe(false);
  });

  it("lays out top to bottom in one band per group", () => {
    const l = autoLayout(d, 100, 50);
    expect(l.image).toEqual([0, 0]);
    expect(l.stem).toEqual([0, 50]);
    expect(l.c2).toEqual([0, 100]);
    expect(l.cat).toEqual([150, 0]); // the neck band starts at the top, right of the backbone
  });
});
