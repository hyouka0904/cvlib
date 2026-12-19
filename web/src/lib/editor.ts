// Pure editing logic of the annotation canvas: history, box geometry and hit tests.
import type { Ann } from "./annotate";

// Undo history of any immutable document (annotations here, pipelines in the pipeline editor).
export interface History<T = Ann[]> { past: T[]; present: T; future: T[] }
const LIMIT = 200;

export const initHistory = <T = Ann[]>(doc: NoInfer<T>): History<T> => ({ past: [], present: doc, future: [] });
export function commit<T>(h: History<T>, next: T): History<T> {
  if (next === h.present) return h;
  return { past: [...h.past, h.present].slice(-LIMIT), present: next, future: [] };
}
export function undo<T>(h: History<T>): History<T> {
  if (!h.past.length) return h;
  return { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] };
}
export function redo<T>(h: History<T>): History<T> {
  if (!h.future.length) return h;
  return { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) };
}

export type Box = [number, number, number, number]; // x, y, w, h
export type Handle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";
export const HANDLES: Handle[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Box from two corners, clipped to the image. */
export function fromCorners(x1: number, y1: number, x2: number, y2: number, W: number, H: number): Box {
  const ax = clamp(Math.min(x1, x2), 0, W), bx = clamp(Math.max(x1, x2), 0, W);
  const ay = clamp(Math.min(y1, y2), 0, H), by = clamp(Math.max(y1, y2), 0, H);
  return [ax, ay, bx - ax, by - ay];
}

export function moveBox(b: Box, dx: number, dy: number, W: number, H: number): Box {
  return [clamp(b[0] + dx, 0, Math.max(0, W - b[2])), clamp(b[1] + dy, 0, Math.max(0, H - b[3])), b[2], b[3]];
}

/** Drag one handle of a box to (x, y). */
export function resizeBox(b: Box, h: Handle, x: number, y: number, W: number, H: number): Box {
  let x1 = b[0], y1 = b[1], x2 = b[0] + b[2], y2 = b[1] + b[3];
  if (h.includes("w")) x1 = x;
  if (h.includes("e")) x2 = x;
  if (h.includes("n")) y1 = y;
  if (h.includes("s")) y2 = y;
  return fromCorners(x1, y1, x2, y2, W, H);
}

export function handlePoint(b: Box, h: Handle): [number, number] {
  const cx = b[0] + b[2] / 2, cy = b[1] + b[3] / 2;
  const x = h.includes("w") ? b[0] : h.includes("e") ? b[0] + b[2] : cx;
  const y = h.includes("n") ? b[1] : h.includes("s") ? b[1] + b[3] : cy;
  return [x, y];
}

// ------------------------------------------------------------------ polygons (flat [x1, y1, x2, y2, ...])
export const isShape = (a: Ann) => a.shape_type === "bbox" || a.shape_type === "polygon";

/** Area by the shoelace formula. */
export function polygonArea(p: number[]): number {
  let s = 0;
  for (let i = 0; i < p.length; i += 2) {
    const j = (i + 2) % p.length;
    s += p[i] * p[j + 1] - p[j] * p[i + 1];
  }
  return Math.abs(s) / 2;
}

/** The [x, y, w, h] box of a box or polygon. */
export function shapeBox(a: Pick<Ann, "shape_type" | "geometry">): Box {
  const g = a.geometry;
  if (a.shape_type !== "polygon") return [g[0], g[1], g[2], g[3]];
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  for (let i = 0; i < g.length; i += 2) {
    x1 = Math.min(x1, g[i]); x2 = Math.max(x2, g[i]);
    y1 = Math.min(y1, g[i + 1]); y2 = Math.max(y2, g[i + 1]);
  }
  return [x1, y1, x2 - x1, y2 - y1];
}

export function pointInPolygon(p: number[], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = p.length - 2; i < p.length; j = i, i += 2) {
    const xi = p[i], yi = p[i + 1], xj = p[j], yj = p[j + 1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Shift a polygon, keeping all of it inside the image. */
export function movePolygon(p: number[], dx: number, dy: number, W: number, H: number): number[] {
  const [bx, by, bw, bh] = shapeBox({ shape_type: "polygon", geometry: p });
  const ddx = clamp(dx, -bx, Math.max(-bx, W - bw - bx)), ddy = clamp(dy, -by, Math.max(-by, H - bh - by));
  return p.map((v, i) => (i % 2 ? v + ddy : v + ddx));
}

export function setVertex(p: number[], vi: number, x: number, y: number, W: number, H: number): number[] {
  const out = [...p];
  out[2 * vi] = clamp(x, 0, W);
  out[2 * vi + 1] = clamp(y, 0, H);
  return out;
}

/** Insert a vertex after vertex ``vi`` (on the edge to the next one). */
export function insertVertex(p: number[], vi: number, x: number, y: number): number[] {
  return [...p.slice(0, 2 * vi + 2), x, y, ...p.slice(2 * vi + 2)];
}

/** Remove a vertex; a triangle keeps all three. */
export function removeVertex(p: number[], vi: number): number[] {
  return p.length <= 6 ? p : [...p.slice(0, 2 * vi), ...p.slice(2 * vi + 2)];
}

/** Midpoints of the edges: the handles that add a vertex when dragged. */
export function midpoints(p: number[]): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < p.length; i += 2) {
    const j = (i + 2) % p.length;
    out.push([(p[i] + p[j]) / 2, (p[i + 1] + p[j + 1]) / 2]);
  }
  return out;
}

export function newPolygon(points: number[], label_id: number): Ann {
  return { shape_type: "polygon", geometry: points.map((v) => Math.round(v * 10) / 10), label_id, attributes: {}, source: "manual", status: "accepted", confidence: null, flag: "" };
}

/** Index of the shape under (x, y): the smallest one, so nested shapes stay reachable; -1 if none. */
export function hitTest(anns: Ann[], x: number, y: number, visible: (a: Ann) => boolean = () => true): number {
  let best = -1, bestArea = Infinity;
  anns.forEach((a, i) => {
    if (!isShape(a) || !visible(a)) return;
    let area: number;
    if (a.shape_type === "polygon") {
      if (!pointInPolygon(a.geometry, x, y)) return;
      area = polygonArea(a.geometry);
    } else {
      const [bx, by, bw, bh] = a.geometry;
      if (!(x >= bx && x <= bx + bw && y >= by && y <= by + bh)) return;
      area = bw * bh;
    }
    if (area < bestArea) { best = i; bestArea = area; }
  });
  return best;
}

export const MIN_BOX = 2; // pixels; smaller drags are treated as clicks

export function newBox(geometry: Box, label_id: number): Ann {
  return { shape_type: "bbox", geometry: geometry.map((v) => Math.round(v * 10) / 10), label_id, attributes: {}, source: "manual", status: "accepted", confidence: null, flag: "" };
}

/** Accept pending predictions (all, or one index); accepted model boxes keep their source and score. */
export function accept(anns: Ann[], index?: number): Ann[] {
  return anns.map((a, i) => ((index === undefined || i === index) && a.status === "pending" ? { ...a, status: "accepted", flag: "" } : a));
}

export function toggleTag(anns: Ann[], tagId: number): Ann[] {
  const has = anns.some((a) => a.shape_type === "tag" && a.label_id === tagId);
  return has
    ? anns.filter((a) => !(a.shape_type === "tag" && a.label_id === tagId))
    : [...anns, { shape_type: "tag", geometry: [], label_id: tagId, attributes: {}, source: "manual", status: "accepted", confidence: null, flag: "" }];
}
