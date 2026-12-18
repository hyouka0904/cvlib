import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import {
  addNode, autoLayout, connect, copyNodes, createsCycle, disconnect, groupNote, moveInput, parseDoc, pasteNodes, removeNodes,
  renameNode, toYaml, uniqueId,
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

const MODELS = import.meta.glob<string>("../../../configs/models/*.yaml", { query: "?raw", import: "default", eager: true });
const commentLines = (text: string) => text.split("\n").map((l) => l.trim()).filter((l) => l.startsWith("#") || / #/.test(l)).map((l) => l.slice(l.indexOf("#")));

describe("comments", () => {
  it("finds the built-in graphs", () => expect(Object.keys(MODELS).length).toBeGreaterThan(10));
  it.each(Object.keys(MODELS))("keeps every comment of %s", (file) => {
    const text = MODELS[file];
    const out = toYaml(parseDoc(text));
    expect(commentLines(out)).toEqual(commentLines(text));
    expect(parse(out)).toEqual(parse(text));
  });

  it("keeps inline comments and moves comments with renames", () => {
    const text = `# head\nname: t\nnodes:\n  # ---------- backbone (tiny)\n  # first conv\n  - {id: a, type: Conv, in: [image], group: backbone}  # stride 2\n  - {id: b, type: Conv, in: [a], group: backbone}\n# the end\noutputs: [b]\n`;
    const d = parseDoc(text);
    expect(groupNote(d, "backbone")).toBe("backbone (tiny)");
    const out = toYaml(renameNode(d, "a", "stem"));
    expect(out).toContain("  # first conv\n  - {id: stem, type: Conv, in: [image], group: backbone}  # stride 2");
    expect(out.startsWith("# head\nname: t")).toBe(true);
    expect(out).toContain("# the end\noutputs: [b]");
    expect(toYaml(removeNodes(d, ["a"]))).not.toContain("first conv");
  });
});

describe("copy and paste", () => {
  const d = { ...parseDoc(SRC), layout: { stem: [0, 0] as [number, number], c2: [0, 100] as [number, number] } };

  it("renames pasted nodes and rewires inside the clip", () => {
    const [d2, ids] = pasteNodes(d, copyNodes(d, ["c2", "stem"]), [40, 40]);
    expect(ids).toEqual(["stem_1", "c2_1"]);
    expect(d2.nodes.slice(-2).map((n) => n.in)).toEqual([["image"], ["stem_1"]]);
    expect(d2.layout.c2_1).toEqual([40, 140]);
    expect(d2.nodes).toHaveLength(5);
  });

  it("writes pasted nodes into their group's section", () => {
    const [d2] = pasteNodes(d, copyNodes(d, ["stem"]), [0, 0]);
    const ids = toYaml(d2).split("\n").filter((l) => /^  - \{id: \w+, type:/.test(l)).map((l) => /id: (\w+)/.exec(l)![1]);
    expect(ids).toEqual(["stem", "c2", "stem_1", "cat"]);
    expect(toYaml(d2).match(/# -+ backbone/g)).toHaveLength(1);
  });

  it("drops wires to nodes the target graph does not have", () => {
    const other = parseDoc("nodes: []\noutputs: []\n");
    const [d2] = pasteNodes(other, copyNodes(d, ["cat"]), [0, 0]);
    expect(d2.nodes[0]).toMatchObject({ id: "cat", in: [] });
  });

  it("does not share args with the original", () => {
    const [d2] = pasteNodes(d, copyNodes(d, ["stem"]), [0, 0]);
    (d2.nodes.at(-1)!.args as { c2: number }).c2 = 99;
    expect(d.nodes[0].args.c2).toBe(16);
  });
});
