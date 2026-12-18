// The graph document the component editor edits (the YAML format of cvlib/graph/spec.py), and pure edits on it.
import { parse, stringify } from "yaml";

export interface GNode { id: string; type: string; in: string[]; args: Record<string, unknown>; group?: string | null }
export interface GDoc {
  name: string;
  task?: string;
  scale?: { depth: number; width: number };
  scales?: Record<string, { depth: number; width: number }>;
  inputs: { id: string; channels: number }[];
  nodes: GNode[];
  outputs: string[];
  layout: Record<string, [number, number]>;
  [key: string]: unknown; // comments are lost, unknown keys are kept
}

export function parseDoc(text: string): GDoc {
  const raw = parse(text) as Record<string, unknown> | null;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("expected a YAML mapping");
  if (!Array.isArray(raw.nodes)) throw new Error("the graph needs a nodes list");
  const nodes = (raw.nodes as Record<string, unknown>[]).map((n) => ({
    id: String(n.id), type: String(n.type), in: ((n.in ?? n.inputs ?? []) as unknown[]).map(String),
    args: (n.args ?? {}) as Record<string, unknown>, group: (n.group as string | null | undefined) ?? null,
  }));
  return {
    ...raw,
    name: String(raw.name ?? "graph"),
    inputs: ((raw.inputs as GDoc["inputs"] | undefined) ?? [{ id: "image", channels: 3 }]).map((i) => ({ id: String(i.id), channels: Number(i.channels ?? 3) })),
    nodes,
    outputs: ((raw.outputs as unknown[] | undefined) ?? []).map(String),
    layout: (raw.layout as GDoc["layout"] | undefined) ?? {},
  };
}

const flow = (v: unknown) => stringify(v, { collectionStyle: "flow", lineWidth: 0, flowCollectionPadding: false }).trim();

/** YAML in the style of the built-in graphs: one line per node, so diffs stay readable. */
export function toYaml(doc: GDoc): string {
  const { nodes, layout, outputs, inputs, name, task, scale, scales, ...rest } = doc;
  const lines: string[] = [];
  lines.push(`name: ${flow(name)}`);
  if (task) lines.push(`task: ${flow(task)}`);
  if (scale) lines.push(`scale: ${flow(scale)}`);
  if (scales && Object.keys(scales).length) {
    lines.push("scales:");
    for (const [k, v] of Object.entries(scales)) lines.push(`  ${flow(k)}: ${flow(v)}`);
  }
  const extra = Object.fromEntries(Object.entries(rest).filter(([, v]) => v !== undefined));
  if (Object.keys(extra).length) lines.push(stringify(extra).trimEnd());
  lines.push("inputs:");
  for (const i of inputs) lines.push(`  - ${flow(i)}`);
  lines.push("nodes:");
  let group: string | null | undefined = undefined;
  for (const n of nodes) {
    if (n.group !== group) {
      group = n.group;
      lines.push(`  # ${"-".repeat(64)} ${group ?? "other"}`);
    }
    const node: Record<string, unknown> = { id: n.id, type: n.type, in: n.in };
    if (Object.keys(n.args).length) node.args = n.args;
    if (n.group) node.group = n.group;
    lines.push(`  - ${flow(node)}`);
  }
  lines.push(`outputs: ${flow(outputs)}`);
  const kept = Object.entries(layout).filter(([id]) => nodes.some((n) => n.id === id) || inputs.some((i) => i.id === id));
  if (kept.length) {
    lines.push("layout:");
    for (const [id, [x, y]] of kept) lines.push(`  ${flow(id)}: [${Math.round(x)}, ${Math.round(y)}]`);
  }
  return lines.join("\n") + "\n";
}

export const nodeIds = (doc: GDoc) => new Set([...doc.inputs.map((i) => i.id), ...doc.nodes.map((n) => n.id)]);

export function uniqueId(doc: GDoc, base: string): string {
  const ids = nodeIds(doc);
  const stem = base.replace(/[^A-Za-z0-9_]/g, "_").replace(/^(\d)/, "_$1") || "node";
  if (!ids.has(stem)) return stem;
  for (let i = 1; ; i++) if (!ids.has(`${stem}_${i}`)) return `${stem}_${i}`;
}

export function addNode(doc: GDoc, type: string, group: string | null, at: [number, number], inputs: string[] = []): [GDoc, string] {
  const id = uniqueId(doc, type.replace(/([a-z0-9])([A-Z])/g, "$1_$2").replace(/([A-Z]+)([A-Z][a-z])/g, "$1_$2").toLowerCase());
  return [{ ...doc, nodes: [...doc.nodes, { id, type, in: inputs, args: {}, group }], layout: { ...doc.layout, [id]: at } }, id];
}

export function removeNodes(doc: GDoc, ids: string[]): GDoc {
  const gone = new Set(ids);
  const layout = { ...doc.layout };
  ids.forEach((id) => delete layout[id]);
  return {
    ...doc,
    nodes: doc.nodes.filter((n) => !gone.has(n.id)).map((n) => (n.in.some((x) => gone.has(x)) ? { ...n, in: n.in.filter((x) => !gone.has(x)) } : n)),
    outputs: doc.outputs.filter((o) => !gone.has(o)),
    layout,
  };
}

export function renameNode(doc: GDoc, from: string, to: string): GDoc {
  if (from === to) return doc;
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(to)) throw new Error("ids use letters, digits and _ and do not start with a digit");
  if (nodeIds(doc).has(to)) throw new Error(`'${to}' is already used`);
  const layout = { ...doc.layout };
  if (from in layout) { layout[to] = layout[from]; delete layout[from]; }
  return {
    ...doc,
    nodes: doc.nodes.map((n) => ({ ...n, id: n.id === from ? to : n.id, in: n.in.map((x) => (x === from ? to : x)) })),
    outputs: doc.outputs.map((o) => (o === from ? to : o)),
    layout,
  };
}

export function updateNode(doc: GDoc, id: string, patch: Partial<GNode>): GDoc {
  return { ...doc, nodes: doc.nodes.map((n) => (n.id === id ? { ...n, ...patch } : n)) };
}

/** Connect ``source`` to input ``index`` of ``target`` (replacing it), or append when index is null. */
export function connect(doc: GDoc, source: string, target: string, index: number | null): GDoc {
  if (source === target) return doc;
  return {
    ...doc,
    nodes: doc.nodes.map((n) => {
      if (n.id !== target) return n;
      const ins = [...n.in];
      if (index == null || index >= ins.length) ins.push(source);
      else ins[index] = source;
      return { ...n, in: ins };
    }),
  };
}

export function disconnect(doc: GDoc, target: string, index: number): GDoc {
  return { ...doc, nodes: doc.nodes.map((n) => (n.id === target ? { ...n, in: n.in.filter((_, i) => i !== index) } : n)) };
}

export function moveInput(doc: GDoc, target: string, index: number, delta: -1 | 1): GDoc {
  return {
    ...doc,
    nodes: doc.nodes.map((n) => {
      const j = index + delta;
      if (n.id !== target || j < 0 || j >= n.in.length) return n;
      const ins = [...n.in];
      [ins[index], ins[j]] = [ins[j], ins[index]];
      return { ...n, in: ins };
    }),
  };
}

/** Would connecting source -> target create a cycle? */
export function createsCycle(doc: GDoc, source: string, target: string): boolean {
  const ins = new Map(doc.nodes.map((n) => [n.id, n.in]));
  const stack = [source];
  const seen = new Set<string>();
  while (stack.length) {
    const id = stack.pop()!;
    if (id === target) return true;
    if (seen.has(id)) continue;
    seen.add(id);
    stack.push(...(ins.get(id) ?? []));
  }
  return false;
}

/** Layered layout, top to bottom, one column band per group (backbone | neck | head) like the usual
 *  architecture diagrams: a node's row is its longest distance from an input, counted within its group. */
export function autoLayout(doc: GDoc, dx = 210, dy = 96): GDoc["layout"] {
  const rank = new Map<string, number>(doc.inputs.map((i) => [i.id, 0]));
  const byId = new Map(doc.nodes.map((n) => [n.id, n]));
  const visiting = new Set<string>();
  const depth = (id: string): number => {
    if (rank.has(id)) return rank.get(id)!;
    const n = byId.get(id);
    if (!n || visiting.has(id)) return 0;
    visiting.add(id);
    const r = n.in.length ? Math.max(...n.in.map(depth)) + 1 : 1;
    visiting.delete(id);
    rank.set(id, r);
    return r;
  };
  doc.nodes.forEach((n) => depth(n.id));
  // bands in order of first appearance; the inputs sit at the top of the first band
  const bands = new Map<string, string[]>();
  const first = doc.nodes[0]?.group ?? "";
  bands.set(first, doc.inputs.map((i) => i.id));
  for (const n of doc.nodes) {
    const g = n.group ?? "";
    bands.set(g, [...(bands.get(g) ?? []), n.id]);
  }
  const out: GDoc["layout"] = {};
  let x0 = 0;
  for (const ids of bands.values()) {
    const top = Math.min(...ids.map((id) => rank.get(id) ?? 0));
    const rows = new Map<number, string[]>();
    for (const id of ids) {
      const r = (rank.get(id) ?? 0) - top;
      rows.set(r, [...(rows.get(r) ?? []), id]);
    }
    const width = Math.max(...[...rows.values()].map((r) => r.length));
    for (const [r, row] of rows) row.forEach((id, k) => { out[id] = [x0 + (k + (width - row.length) / 2) * dx, r * dy]; });
    x0 += width * dx + dx / 2;
  }
  return out;
}
