// Class masks of semantic segmentation projects (cvlib/annotate/semseg.py): one uint8 per pixel at the image's
// size, the value a project label id (1..254); 0 = not labelled. Two layers per image: the confirmed label mask
// and the model's pending mask (only where the label is 0).

export const UNLABELLED = 0;

/** How a filled polygon treats pixels that already have a class. */
export type OverlapRule = "overwrite" | "keep";

export interface MaskLayer { width: number; height: number; data: Uint8Array; exists: boolean }

/** Pixels whose centre lies inside the polygon (even-odd rule), as a 0/1 mask. ``pts`` = [x0, y0, x1, y1, ...]
 * in image pixels; a pixel (x, y) covers [x, x+1) × [y, y+1); a centre on the left or top edge is inside,
 * one on the right or bottom edge outside. */
export function polygonPixels(pts: number[], width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height);
  const n = pts.length / 2;
  if (n < 3) return out;
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < n; i++) { minY = Math.min(minY, pts[2 * i + 1]); maxY = Math.max(maxY, pts[2 * i + 1]); }
  const y0 = Math.max(0, Math.floor(minY)), y1 = Math.min(height - 1, Math.ceil(maxY));
  const xs: number[] = [];
  for (let y = y0; y <= y1; y++) {
    const yc = y + 0.5;
    xs.length = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const ax = pts[2 * i], ay = pts[2 * i + 1], bx = pts[2 * j], by = pts[2 * j + 1];
      if ((ay <= yc && yc < by) || (by <= yc && yc < ay)) xs.push(ax + ((yc - ay) * (bx - ax)) / (by - ay));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      // centres in [left, right): a pixel on two polygons' shared edge belongs to one of them
      const from = Math.max(0, Math.ceil(xs[k] - 0.5)), to = Math.min(width - 1, Math.ceil(xs[k + 1] - 0.5) - 1);
      if (to >= from) out.fill(1, y * width + from, y * width + to + 1);
    }
  }
  return out;
}

/** Pixels under a brush of ``diameter`` drawn along ``pts`` = [x0, y0, x1, y1, ...] (image pixels), as a 0/1 mask: pixel
 * centres within the radius of the path, and always the pixels the path starts and turns in (thin brushes). */
export function strokePixels(pts: number[], diameter: number, width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height);
  const r = Math.max(diameter, 1) / 2;
  for (let i = 0; i < pts.length; i += 2) {
    const bx = pts[i], by = pts[i + 1], ax = i ? pts[i - 2] : bx, ay = i ? pts[i - 1] : by;
    const px = Math.floor(bx), py = Math.floor(by);
    if (px >= 0 && py >= 0 && px < width && py < height) out[py * width + px] = 1;
    const dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - r)), x1 = Math.min(width - 1, Math.ceil(Math.max(ax, bx) + r));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by) - r)), y1 = Math.min(height - 1, Math.ceil(Math.max(ay, by) + r));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const cx = x + 0.5 - ax, cy = y + 0.5 - ay;
        const t = len2 ? Math.min(1, Math.max(0, (cx * dx + cy * dy) / len2)) : 0;
        const ex = cx - t * dx, ey = cy - t * dy;
        if (ex * ex + ey * ey <= r * r) out[y * width + x] = 1;
      }
    }
  }
  return out;
}

/** The pending layer with ``region`` proposed as ``value`` where nothing is labelled (a selection kept for review). */
export function proposeRegion(label: Uint8Array, pending: Uint8Array, region: Uint8Array, value: number): Uint8Array {
  const out = pending.slice();
  for (let i = 0; i < out.length; i++) if (region[i] && label[i] === UNLABELLED) out[i] = value;
  return out;
}

/** Pixels a fill of ``region`` with ``value`` would change under ``rule`` (the preview), as a 0/1 mask. */
export function fillChanges(label: Uint8Array, region: Uint8Array, value: number, rule: OverlapRule): Uint8Array {
  const out = new Uint8Array(label.length);
  for (let i = 0; i < label.length; i++) {
    if (region[i] && label[i] !== value && (rule === "overwrite" || label[i] === UNLABELLED)) out[i] = 1;
  }
  return out;
}

/** The label mask after filling ``region`` with ``value`` (0 erases back to unlabelled). Under ``keep`` only
 * unlabelled pixels take the class; ``overwrite`` replaces any class. Erasing ignores the rule. */
export function fillRegion(label: Uint8Array, region: Uint8Array, value: number, rule: OverlapRule): Uint8Array {
  const out = label.slice();
  for (let i = 0; i < out.length; i++) {
    if (region[i] && (value === UNLABELLED || rule === "overwrite" || out[i] === UNLABELLED)) out[i] = value;
  }
  return out;
}

/** Accept the model's pending classes (inside ``region``, or everywhere): they become labels where nothing is
 * labelled yet; the accepted pending pixels are cleared. With ``classes``, pending pixels of other values (a class
 * deleted since pre-labelling) are dropped instead of copied, so the label layer only holds project classes. */
export function acceptPending(label: Uint8Array, pending: Uint8Array, region: Uint8Array | null = null, classes: readonly number[] | null = null): { label: Uint8Array; pending: Uint8Array } {
  const l = label.slice(), p = pending.slice();
  const known = classes ? new Uint8Array(256) : null;
  if (known && classes) for (const c of classes) known[c] = 1;
  for (let i = 0; i < l.length; i++) {
    if (p[i] && (!region || region[i])) {
      if (l[i] === UNLABELLED && (!known || known[p[i]])) l[i] = p[i];
      p[i] = UNLABELLED;
    }
  }
  return { label: l, pending: p };
}

/** Drop pending classes inside ``region`` (or all of them). */
export function rejectPending(pending: Uint8Array, region: Uint8Array | null = null): Uint8Array {
  if (!region) return new Uint8Array(pending.length);
  const p = pending.slice();
  for (let i = 0; i < p.length; i++) if (region[i]) p[i] = UNLABELLED;
  return p;
}

/** Pending pixels a person sees: only where nothing is labelled (a label always wins). */
export function visiblePending(label: Uint8Array, pending: Uint8Array): Uint8Array {
  if (histogram(pending)[UNLABELLED] === pending.length) return pending; // no predictions: nothing to hide
  const p = pending.slice();
  for (let i = 0; i < p.length; i++) if (label[i] !== UNLABELLED) p[i] = UNLABELLED;
  return p;
}

const counted = new WeakMap<Uint8Array, Uint32Array>();
/** Pixel count per value (0..255). An edit makes a new mask and never writes into an old one, so each is counted once. */
export function histogram(mask: Uint8Array): Uint32Array {
  const known = counted.get(mask);
  if (known) return known;
  const h = new Uint32Array(256);
  counted.set(mask, h);
  for (let i = 0; i < mask.length; i++) h[mask[i]]++;
  return h;
}

export function hexToRgb(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return [255, 255, 255];
  const v = parseInt(m[1], 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

/** The colour of every value as one number per pixel, as a canvas keeps it (values without a colour are transparent). */
export function palette(colors: Map<number, string>): Uint32Array {
  const lut = new Uint8Array(256 * 4);
  for (const [id, c] of colors) lut.set([...hexToRgb(c), 255], id * 4);
  return new Uint32Array(lut.buffer);
}

/** Part of an image: left, top, width, height. */
export type Part = [number, number, number, number];

/** The smallest part of the image that holds every pixel in which two masks differ; null when they are the same. */
export function changedPart(a: Uint8Array, b: Uint8Array, width: number, height: number): Part | null {
  const n = width * height;
  // four pixels at a time where memory allows it: most of a mask is the same after an edit
  const words = a.byteOffset % 4 === 0 && b.byteOffset % 4 === 0 ? n >> 2 : 0;
  const wa = new Uint32Array(words ? a.buffer : new ArrayBuffer(0), words ? a.byteOffset : 0, words);
  const wb = new Uint32Array(words ? b.buffer : new ArrayBuffer(0), words ? b.byteOffset : 0, words);
  let i = 0;
  while (i < words && wa[i] === wb[i]) i++;
  i *= 4;
  while (i < n && a[i] === b[i]) i++;
  if (i === n) return null;
  let j = n - 1;
  while (j >= words * 4 && a[j] === b[j]) j--;
  if (j < words * 4) {
    let w = words - 1;
    while (wa[w] === wb[w]) w--;
    j = 4 * w + 3;
    while (a[j] === b[j]) j--;
  }
  const y0 = Math.floor(i / width), y1 = Math.floor(j / width);
  let x0 = width, x1 = -1;
  for (let y = y0; y <= y1; y++) {
    const row = y * width;
    for (let x = 0; x < x0; x++) if (a[row + x] !== b[row + x]) x0 = x;
    for (let x = width - 1; x > x1; x--) if (a[row + x] !== b[row + x]) x1 = x;
  }
  return [x0, y0, x1 - x0 + 1, y1 - y0 + 1];
}

/** RGBA pixels of a part of a mask. */
export function maskRgba(mask: Uint8Array, colors: Uint32Array, width: number, [x, y, w, h]: Part): Uint8ClampedArray {
  const out = new Uint32Array(w * h);
  for (let r = 0, o = 0; r < h; r++) for (let i = (y + r) * width + x, end = i + w; i < end; i++) out[o++] = colors[mask[i]];
  return new Uint8ClampedArray(out.buffer);
}

/** Values in ``mask`` that are neither 0 nor one of ``ids`` (e.g. a class deleted from the project). */
export function unknownValues(mask: Uint8Array, ids: Iterable<number>): number[] {
  const ok = new Set([UNLABELLED, ...ids]);
  const h = histogram(mask);
  const out: number[] = [];
  h.forEach((n, v) => { if (n && !ok.has(v)) out.push(v); });
  return out;
}

async function pipe(data: Uint8Array, stream: CompressionStream | DecompressionStream): Promise<Uint8Array> {
  const buf = await new Response(new Response(data as BodyInit).body!.pipeThrough(stream)).arrayBuffer();
  return new Uint8Array(buf);
}

/** zlib (RFC 1950) compression, as Python's ``zlib`` reads and writes it. */
export const deflate = (data: Uint8Array) => pipe(data, new CompressionStream("deflate"));
export const inflate = (data: Uint8Array) => pipe(data, new DecompressionStream("deflate"));
