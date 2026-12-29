// Pure editing logic of the annotation canvas: history, box geometry and hit tests.
import type { Ann } from "./annotate";

// Undo history of any immutable document (annotations here, pipelines in the pipeline editor).
export interface History<T = Ann[]> { past: T[]; present: T; future: T[] }
const LIMIT = 200;

export const initHistory = <T = Ann[]>(doc: NoInfer<T>): History<T> => ({ past: [], present: doc, future: [] });
export function commit<T>(h: History<T>, next: T, limit = LIMIT): History<T> {
  if (next === h.present) return h;
  return { past: [...h.past, h.present].slice(-limit), present: next, future: [] };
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

// ------------------------------------------------------------------ rotated boxes [cx, cy, w, h, degrees clockwise]
const RAD = Math.PI / 180;
const round1 = (v: number) => Math.round(v * 10) / 10;
/** An angle in (-180, 180]. */
export const normAngle = (d: number) => { const a = ((d % 360) + 360) % 360; return a > 180 ? a - 360 : a; };

/** A point of the box's own axes (from its centre) on the image. */
function outward(g: number[], u: number, v: number): [number, number] {
  const c = Math.cos(g[4] * RAD), s = Math.sin(g[4] * RAD);
  return [g[0] + u * c - v * s, g[1] + u * s + v * c];
}
function inward(g: number[], x: number, y: number): [number, number] {
  const c = Math.cos(g[4] * RAD), s = Math.sin(g[4] * RAD), dx = x - g[0], dy = y - g[1];
  return [dx * c + dy * s, dy * c - dx * s];
}
/** The corners, flat: left top, right top, right bottom, left bottom before the box was turned. */
export function rotatedCorners(g: number[]): number[] {
  const w = g[2] / 2, h = g[3] / 2;
  return [outward(g, -w, -h), outward(g, w, -h), outward(g, w, h), outward(g, -w, h)].flat();
}
export function rotatedHandle(g: number[], h: Handle): [number, number] {
  return outward(g, (h.includes("w") ? -1 : h.includes("e") ? 1 : 0) * g[2] / 2, (h.includes("n") ? -1 : h.includes("s") ? 1 : 0) * g[3] / 2);
}
/** The handle that turns the box: ``gap`` pixels above its upper side. */
export const turnHandle = (g: number[], gap: number): [number, number] => outward(g, 0, -g[3] / 2 - gap);
/** Drag a side or corner to (x, y); the opposite one stays where it is. */
export function resizeRotated(g: number[], h: Handle, x: number, y: number): number[] {
  const [u, v] = inward(g, x, y);
  let u1 = -g[2] / 2, u2 = g[2] / 2, v1 = -g[3] / 2, v2 = g[3] / 2;
  if (h.includes("w")) u1 = Math.min(u, u2 - MIN_BOX);
  if (h.includes("e")) u2 = Math.max(u, u1 + MIN_BOX);
  if (h.includes("n")) v1 = Math.min(v, v2 - MIN_BOX);
  if (h.includes("s")) v2 = Math.max(v, v1 + MIN_BOX);
  const [cx, cy] = outward(g, (u1 + u2) / 2, (v1 + v2) / 2);
  return [cx, cy, u2 - u1, v2 - v1, g[4]];
}
/** Turn the box so that its upper side looks at (x, y); ``snap`` to steps of 15 degrees. */
export function turnTo(g: number[], x: number, y: number, snap = false): number[] {
  const deg = Math.atan2(y - g[1], x - g[0]) / RAD + 90;
  return [...g.slice(0, 4), normAngle(snap ? Math.round(deg / 15) * 15 : deg)];
}
/** Shift a rotated box; its centre stays inside the image. */
export function moveRotated(g: number[], dx: number, dy: number, W: number, H: number): number[] {
  return [clamp(g[0] + dx, 0, W), clamp(g[1] + dy, 0, H), ...g.slice(2)];
}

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
export const isShape = (a: Ann) => a.shape_type === "bbox" || a.shape_type === "polygon" || a.shape_type === "rotated_box";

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
  const g = a.shape_type === "rotated_box" ? rotatedCorners(a.geometry) : a.geometry;
  if (a.shape_type !== "polygon" && a.shape_type !== "rotated_box") return [g[0], g[1], g[2], g[3]];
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
  return newShape("polygon", points, label_id);
}

export function newShape(shape_type: "bbox" | "polygon" | "rotated_box", geometry: number[], label_id: number): Ann {
  return { shape_type, geometry: geometry.map(round1), label_id, attributes: {}, source: "manual", status: "accepted", confidence: null, flag: "" };
}

/** Index of the shape under (x, y): the smallest one, so nested shapes stay reachable; -1 if none. */
export function hitTest(anns: Ann[], x: number, y: number, visible: (a: Ann) => boolean = () => true): number {
  let best = -1, bestArea = Infinity;
  anns.forEach((a, i) => {
    if (!isShape(a) || !visible(a)) return;
    let area: number;
    if (a.shape_type === "polygon" || a.shape_type === "rotated_box") {
      const p = a.shape_type === "polygon" ? a.geometry : rotatedCorners(a.geometry);
      if (!pointInPolygon(p, x, y)) return;
      area = polygonArea(p);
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
  return newShape("bbox", geometry, label_id);
}

/** A shape without its prediction: gone, or a text box somebody drew without the text a model read in it. */
export function rejected(a: Ann): Ann | null {
  if (!a.attributes._drawn) return null;
  const attributes: Record<string, unknown> = { ...a.attributes, text: "" };
  delete attributes._drawn;
  return { ...a, attributes, status: "accepted", confidence: null };
}
export const rejectAll = (anns: Ann[]): Ann[] => anns.flatMap((a) => (a.status === "pending" ? rejected(a) ?? [] : a));

/** Anomaly projects: tag 1 says the image is normal, a defect's tag has the number of its label + 1. An image is either normal
 * or has defects, so one replaces the other. */
export const GOOD_TAG = 1;
export function markGood(anns: Ann[]): Ann[] {
  return toggleTag(anns.filter((a) => a.shape_type === "tag" && a.label_id === GOOD_TAG && a.status === "accepted"), GOOD_TAG);
}
export function withDefect(anns: Ann[]): Ann[] {
  return anns.filter((a) => !(a.shape_type === "tag" && a.label_id === GOOD_TAG));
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
