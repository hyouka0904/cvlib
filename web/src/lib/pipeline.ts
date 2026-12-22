// Pipelines (cvlib/pipeline/spec.py): a named graph of typed nodes. Pure editing functions for the
// pipeline editor; every function returns a new spec and never changes its argument.
import YAML from "yaml";

import type { ObjectSchema } from "../components/SchemaForm";

export interface PNode { type: string; params?: Record<string, unknown>; inputs?: Record<string, string>; position?: [number, number] }
export interface PSpec { version: number; name: string; description?: string; nodes: Record<string, PNode> }

export interface PortInfo { type: string; required: boolean; description: string }
export interface NodeType {
  type: string;
  category: string; // input | model | tracker | visualization | output
  label: string;
  description: string;
  schema: ObjectSchema;
  inputs: Record<string, PortInfo>;
  outputs: Record<string, string>;
  one_of_inputs: string[];
  exclusive_inputs?: string[]; // at most one of these may be connected
  needs_video: boolean;
  is_video: boolean;
}
export interface NodeCatalog { nodes: NodeType[]; default_tracker: string; trackers: string[]; port_types: Record<string, string>; accepts: Record<string, string[]> }
export interface PIssue { level: "error" | "warning"; message: string; node: string | null; field: string | null }

export const CATEGORIES = ["input", "model", "transform", "tracker", "visualization", "output"];
export const PORT_COLOR: Record<string, string> = {
  Image: "var(--blue)", VideoFrame: "var(--blue)", Detections: "var(--gold)", InstanceMasks: "#c084fc",
  Tracks: "var(--accent)", RenderedFrame: "#f472b6", Crops: "#60a5fa", Classifications: "#a3e635", SegMask: "#fb923c",
};

export const emptySpec = (name = "pipeline"): PSpec => ({ version: 1, name, nodes: {} });

/** ``node.port`` → [node, port]. */
export function splitRef(ref: string): [string, string] {
  const i = ref.lastIndexOf(".");
  return i < 0 ? [ref, ""] : [ref.slice(0, i), ref.slice(i + 1)];
}

export function compatible(accepts: Record<string, string[]>, portType: string, valueType: string): boolean {
  return (accepts[portType] ?? [portType]).includes(valueType);
}

const ID = /^[A-Za-z_][A-Za-z0-9_-]{0,63}$/;

/** A free id from a base name: tracker, tracker_2, ... */
export function freeId(spec: PSpec, base: string): string {
  const clean = base.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[^A-Za-z_]+/, "") || "node";
  if (!(clean in spec.nodes)) return clean;
  for (let i = 2; ; i++) if (!(`${clean}_${i}` in spec.nodes)) return `${clean}_${i}`;
}

export function addNode(spec: PSpec, type: NodeType, position: [number, number], id?: string): [PSpec, string] {
  const model = { instance_seg_model: "segmenter", classification_model: "classifier", segmentation_model: "segmenter", keypoint_model: "keypointer", action_model: "action" }[type.type] ?? "detector";
  const base = type.type === "mask_output" ? "masks" : type.type === "pose_input" ? "poses" : type.type === "action_output" ? "actions"
    : ({ input: type.is_video ? "video" : "images", model, tracker: "tracker", visualization: "viz" }[type.category] ?? type.type);
  const nid = id ?? freeId(spec, base);
  if (nid in spec.nodes) throw new Error(`a node '${nid}' exists`);
  return [{ ...spec, nodes: { ...spec.nodes, [nid]: { type: type.type, position } } }, nid];
}

/** Drop every input that refers to a removed node. */
function dropRefs(nodes: Record<string, PNode>, gone: Set<string>): Record<string, PNode> {
  return Object.fromEntries(Object.entries(nodes).map(([k, n]) => {
    if (!n.inputs) return [k, n];
    const inputs = Object.fromEntries(Object.entries(n.inputs).filter(([, r]) => !gone.has(splitRef(r)[0])));
    return [k, { ...n, inputs }];
  }));
}

export function removeNodes(spec: PSpec, ids: string[]): PSpec {
  const gone = new Set(ids);
  const kept = Object.fromEntries(Object.entries(spec.nodes).filter(([k]) => !gone.has(k)));
  return { ...spec, nodes: dropRefs(kept, gone) };
}

export function renameNode(spec: PSpec, from: string, to: string): PSpec {
  if (from === to) return spec;
  if (!ID.test(to)) throw new Error("an id starts with a letter or _ and has letters, digits, _ or - (up to 64)");
  if (to in spec.nodes) throw new Error(`a node '${to}' exists`);
  const nodes: Record<string, PNode> = {};
  for (const [k, n] of Object.entries(spec.nodes)) {
    const inputs = n.inputs && Object.fromEntries(Object.entries(n.inputs).map(([p, r]) => {
      const [src, port] = splitRef(r);
      return [p, src === from ? `${to}.${port}` : r];
    }));
    nodes[k === from ? to : k] = inputs ? { ...n, inputs } : n;
  }
  return { ...spec, nodes };
}

/** Does connecting ``src`` → ``dst`` close a loop? */
export function createsCycle(spec: PSpec, src: string, dst: string): boolean {
  if (src === dst) return true;
  const seen = new Set<string>();
  const stack = [src];
  while (stack.length) { // walk upstream from src: a loop if dst is found there
    const n = stack.pop()!;
    if (n === dst) return true;
    if (seen.has(n)) continue;
    seen.add(n);
    for (const r of Object.values(spec.nodes[n]?.inputs ?? {})) stack.push(splitRef(r)[0]);
  }
  return false;
}

/** Why ``src.srcPort`` → ``dst.dstPort`` is not allowed, or null. */
export function connectionError(spec: PSpec, types: Map<string, NodeType>, accepts: Record<string, string[]>,
  src: string, srcPort: string, dst: string, dstPort: string): string | null {
  const s = types.get(spec.nodes[src]?.type ?? ""), d = types.get(spec.nodes[dst]?.type ?? "");
  if (!s || !d) return "unknown node type";
  const out = s.outputs[srcPort], inp = d.inputs[dstPort];
  if (!out || !inp) return "no such port";
  if (!compatible(accepts, inp.type, out)) return `${dstPort} takes ${inp.type}, not ${out}`;
  if (createsCycle(spec, src, dst)) return "this would make a cycle";
  return null;
}

/** Connect (replacing whatever fed that input before). With ``exclusive`` (the node's exclusive inputs),
 *  connecting one of them drops the others: a classifier reads whole images or crops, never both. */
export function connect(spec: PSpec, src: string, srcPort: string, dst: string, dstPort: string, exclusive: string[] = []): PSpec {
  const n = spec.nodes[dst];
  const kept = exclusive.includes(dstPort)
    ? Object.fromEntries(Object.entries(n.inputs ?? {}).filter(([k]) => k === dstPort || !exclusive.includes(k)))
    : n.inputs;
  return { ...spec, nodes: { ...spec.nodes, [dst]: { ...n, inputs: { ...kept, [dstPort]: `${src}.${srcPort}` } } } };
}

export function disconnect(spec: PSpec, dst: string, dstPort: string): PSpec {
  const n = spec.nodes[dst];
  if (!n?.inputs || !(dstPort in n.inputs)) return spec;
  const inputs = { ...n.inputs };
  delete inputs[dstPort];
  return { ...spec, nodes: { ...spec.nodes, [dst]: { ...n, inputs } } };
}

export function setParam(spec: PSpec, id: string, key: string, value: unknown): PSpec {
  const n = spec.nodes[id];
  const params = { ...n.params };
  if (value === undefined) delete params[key];
  else params[key] = value;
  return { ...spec, nodes: { ...spec.nodes, [id]: { ...n, params } } };
}

/** Change a node's type (e.g. SORT ↔ ByteTrack): parameters the new type does not have are dropped,
 *  and inputs the new type has no port for. */
export function changeType(spec: PSpec, id: string, type: NodeType): PSpec {
  const n = spec.nodes[id];
  const known = new Set(Object.keys(type.schema.properties ?? {}));
  const params = Object.fromEntries(Object.entries(n.params ?? {}).filter(([k]) => known.has(k)));
  const inputs = Object.fromEntries(Object.entries(n.inputs ?? {}).filter(([k]) => k in type.inputs));
  return { ...spec, nodes: { ...spec.nodes, [id]: { ...n, type: type.type, params, inputs } } };
}

export function moveNodes(spec: PSpec, moves: Record<string, [number, number]>): PSpec {
  const nodes = { ...spec.nodes };
  for (const [k, p] of Object.entries(moves)) if (nodes[k]) nodes[k] = { ...nodes[k], position: [Math.round(p[0]), Math.round(p[1])] };
  return { ...spec, nodes };
}

/** Positions for nodes that have none: a column per depth (inputs left, outputs right). */
export function autoLayout(spec: PSpec): PSpec {
  const depth = new Map<string, number>();
  const visit = (id: string, trail: Set<string>): number => {
    if (depth.has(id)) return depth.get(id)!;
    if (trail.has(id)) return 0; // a cycle: validation reports it
    trail.add(id);
    const ups = Object.values(spec.nodes[id]?.inputs ?? {}).map((r) => splitRef(r)[0]).filter((u) => u in spec.nodes);
    const d = ups.length ? Math.max(...ups.map((u) => visit(u, trail))) + 1 : 0;
    depth.set(id, d);
    return d;
  };
  const rows = new Map<number, number>();
  const moves: Record<string, [number, number]> = {};
  for (const id of Object.keys(spec.nodes)) {
    const d = visit(id, new Set());
    const r = rows.get(d) ?? 0;
    rows.set(d, r + 1);
    if (!spec.nodes[id].position) moves[id] = [d * 260, r * 150];
  }
  return Object.keys(moves).length ? moveNodes(spec, moves) : spec;
}

export function parseSpec(text: string): PSpec {
  const d = YAML.parse(text);
  if (!d || typeof d !== "object" || Array.isArray(d)) throw new Error("a pipeline file must be a mapping");
  if (d.nodes != null && (typeof d.nodes !== "object" || Array.isArray(d.nodes))) throw new Error("'nodes' must map node ids to nodes");
  const version = d.version ?? 1;
  if (!Number.isInteger(version)) throw new Error(`'version' must be a whole number, not ${JSON.stringify(version)}`);
  const nodes: Record<string, PNode> = {};
  for (const [k, n] of Object.entries((d.nodes ?? {}) as Record<string, unknown>)) {
    if (!n || typeof n !== "object" || Array.isArray(n) || !("type" in n)) throw new Error(`node '${k}' needs a 'type'`);
    const { position, inputs, params, ...rest } = n as Record<string, unknown>;
    const isMap = (v: unknown) => v != null && typeof v === "object" && !Array.isArray(v);
    if (inputs != null && (!isMap(inputs) || Object.values(inputs as object).some((r) => typeof r !== "string")))
      throw new Error(`node '${k}': 'inputs' must map ports to 'node.port'`);
    if (params != null && !isMap(params)) throw new Error(`node '${k}': 'params' must be a mapping`);
    // like the server, a position that is not two numbers is dropped (the editor lays the node out again)
    const pos = Array.isArray(position) && position.length === 2 && position.every((v) => typeof v === "number" && Number.isFinite(v))
      ? { position: position as [number, number] } : {};
    nodes[k] = { ...rest, type: String(rest.type), ...(inputs != null ? { inputs: inputs as Record<string, string> } : {}),
      ...(params != null ? { params: params as Record<string, unknown> } : {}), ...pos } as PNode;
  }
  return { version, name: String(d.name ?? "pipeline"), ...(d.description ? { description: String(d.description) } : {}), nodes };
}

export const toYaml = (spec: PSpec): string => YAML.stringify(spec);

/** Issues grouped by node and by node field; issues without a node are global. */
export function groupIssues(issues: PIssue[], spec: PSpec) {
  const byNode = new Map<string, PIssue[]>();
  const global: PIssue[] = [];
  for (const i of issues) {
    if (i.node && i.node in spec.nodes) byNode.set(i.node, [...(byNode.get(i.node) ?? []), i]);
    else global.push(i);
  }
  return { byNode, global };
}
