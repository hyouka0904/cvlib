// Pure editing logic of the annotation canvas: history, box geometry and hit tests.
import type { Ann } from "./annotate";

export interface History { past: Ann[][]; present: Ann[]; future: Ann[][] }
const LIMIT = 200;

export const initHistory = (anns: Ann[]): History => ({ past: [], present: anns, future: [] });
export function commit(h: History, next: Ann[]): History {
  if (next === h.present) return h;
  return { past: [...h.past, h.present].slice(-LIMIT), present: next, future: [] };
}
export function undo(h: History): History {
  if (!h.past.length) return h;
  return { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] };
}
export function redo(h: History): History {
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

/** Index of the box under (x, y): the smallest one, so nested boxes stay reachable; -1 if none. */
export function hitTest(anns: Ann[], x: number, y: number, visible: (a: Ann) => boolean = () => true): number {
  let best = -1, bestArea = Infinity;
  anns.forEach((a, i) => {
    if (a.shape_type !== "bbox" || !visible(a)) return;
    const [bx, by, bw, bh] = a.geometry;
    if (x >= bx && x <= bx + bw && y >= by && y <= by + bh && bw * bh < bestArea) {
      best = i;
      bestArea = bw * bh;
    }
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
