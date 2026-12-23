// Panoptic masks (cvlib/annotate/panoptic.py): pixels hold segment numbers 1..254, a table gives every segment its class.
import { hexToRgb, histogram } from "./semseg";

export type SegmentTable = Record<number, number>;
export const MAX_SEGMENTS = 254;
export interface SegmentClass { id: number; color: string; isthing?: boolean }

export const isStuff = (c?: SegmentClass) => c?.isthing === false;

/** The colour of a segment: that of its class, a little different for each object. The same as in the server's previews. */
export function segmentColor(k: number, c?: SegmentClass): string {
  if (!c) return "#888888";
  if (isStuff(c)) return c.color;
  const f = 0.65 + 0.7 * ((k * 0.618) % 1);
  return `#${hexToRgb(c.color).map((v) => Math.min(255, Math.floor(v * f)).toString(16).padStart(2, "0")).join("")}`;
}

/** The lowest segment number that no pixel of the layers has; null when an image is full. */
export function freeSegment(...layers: Uint8Array[]): number | null {
  const h = layers.map(histogram);
  for (let k = 1; k <= MAX_SEGMENTS; k++) if (h.every((x) => !x[k])) return k;
  return null;
}

/** The segment that new pixels of class ``c`` belong to: the one segment of a stuff class, the chosen object of a thing, or a
 * new segment. */
export function targetSegment(label: Uint8Array, pending: Uint8Array, table: SegmentTable, c: SegmentClass, object: number | null): number | null {
  if (isStuff(c)) {
    const h = histogram(label);
    for (let k = 1; k <= MAX_SEGMENTS; k++) if (h[k] && table[k] === c.id) return k;
  } else if (object != null) return object;
  return freeSegment(label, pending);
}

/** The mask with one segment per stuff class. */
export function mergeStuff(label: Uint8Array, table: SegmentTable, classes: SegmentClass[]): Uint8Array {
  const stuff = new Set(classes.filter(isStuff).map((c) => c.id));
  const h = histogram(label), lut = Uint8Array.from({ length: 256 }, (_, i) => i), first = new Map<number, number>();
  let changed = false;
  for (let k = 1; k <= MAX_SEGMENTS; k++) {
    if (!h[k] || !stuff.has(table[k])) continue;
    const f = first.get(table[k]);
    if (f == null) first.set(table[k], k); else { lut[k] = f; changed = true; }
  }
  return changed ? label.map((v) => lut[v]) : label;
}

/** Pixels per class. */
export function classPixels(hist: Uint32Array, table: SegmentTable): Map<number, number> {
  const out = new Map<number, number>();
  for (let k = 1; k <= MAX_SEGMENTS; k++) if (hist[k]) out.set(table[k], (out.get(table[k]) ?? 0) + hist[k]);
  return out;
}
