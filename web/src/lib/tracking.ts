// Tracking results in the viewer: per-frame lookup, track summaries, trails and colours.
import type { PoseRow, TrackFrame } from "./api";

export type TrackRow = TrackFrame["t"][number];

/** The same colour for a track id everywhere: the server's visualization uses the same formula (cvlib/pipeline/nodes.py). */
export function trackColor(id: number): string {
  return `hsl(${(id * 47) % 360} 100% 62%)`;
}

export class TrackIndex {
  readonly byFrame = new Map<number, TrackRow[]>();
  readonly frames: number[];
  /** id -> [frame, cx, cy] of the frames it is tracked on (lost frames excluded), in frame order */
  readonly paths = new Map<number, [number, number, number][]>();

  constructor(rows: TrackFrame[]) {
    this.frames = rows.map((r) => r.f).sort((a, b) => a - b);
    for (const r of rows) {
      this.byFrame.set(r.f, r.t);
      for (const row of r.t) {
        if (row[7] !== "t") continue;
        const p = this.paths.get(row[0]) ?? [];
        p.push([r.f, (row[1] + row[3]) / 2, row[4]]); // bottom centre: where an object stands
        this.paths.set(row[0], p);
      }
    }
    for (const p of this.paths.values()) p.sort((a, b) => a[0] - b[0]);
  }

  at(f: number): TrackRow[] {
    return this.byFrame.get(f) ?? [];
  }

  /** Path points of a track up to frame ``f``, at most ``length`` frames back. */
  trail(id: number, f: number, length: number): [number, number][] {
    const p = this.paths.get(id) ?? [];
    let lo = 0, hi = p.length; // p is in frame order: find the last point of the trail, then walk back
    while (lo < hi) { const m = (lo + hi) >> 1; if (p[m][0] <= f) lo = m + 1; else hi = m; }
    let from = lo;
    while (from > 0 && p[from - 1][0] > f - length) from--;
    return p.slice(from, lo).map(([, x, y]) => [x, y]);
  }
}

export interface TrackSummary { id: number; cls: number; start: number; end: number; frames: number; lost: number; score: number }

/** One row per track id: first and last tracked frame, frames tracked and lost, the most common class, mean score. */
export function summarize(rows: TrackFrame[]): TrackSummary[] {
  const acc = new Map<number, { start: number; end: number; frames: number; lost: number; score: number; cls: Map<number, number> }>();
  for (const r of rows) {
    for (const row of r.t) {
      const a = acc.get(row[0]) ?? { start: Infinity, end: -Infinity, frames: 0, lost: 0, score: 0, cls: new Map() };
      if (row[7] === "t") {
        a.start = Math.min(a.start, r.f);
        a.end = Math.max(a.end, r.f);
        a.frames += 1;
        a.score += row[5];
        a.cls.set(row[6], (a.cls.get(row[6]) ?? 0) + 1);
      } else a.lost += 1;
      acc.set(row[0], a);
    }
  }
  return [...acc.entries()].filter(([, a]) => a.frames > 0).map(([id, a]) => ({
    id, start: a.start, end: a.end, frames: a.frames, lost: a.lost, score: a.score / a.frames,
    cls: [...a.cls.entries()].sort((x, y) => y[1] - x[1] || x[0] - y[0])[0][0],
  })).sort((x, y) => x.id - y.id);
}

/** The processed frame nearest to ``f`` in a direction (videos read with a stride skip frames). */
export function stepFrame(frames: number[], f: number, dir: 1 | -1): number {
  if (!frames.length) return f;
  if (dir > 0) return frames.find((g) => g > f) ?? frames[frames.length - 1];
  for (let i = frames.length - 1; i >= 0; i--) if (frames[i] < f) return frames[i];
  return frames[0];
}

/** The first processed frame from ``f`` on (the last one after the end): a link, a segment's start or the slider may
 * name a frame that a video read with a stride skips. */
export function processedFrame(frames: number[], f: number): number {
  let lo = 0, hi = frames.length; // first index with a frame >= f
  while (lo < hi) { const m = (lo + hi) >> 1; if (frames[m] >= f) hi = m; else lo = m + 1; }
  return frames[Math.min(lo, frames.length - 1)] ?? f;
}

export interface DrawOpts { ids: boolean; scores: boolean; trails: boolean; trailLength: number; lost: boolean; gt: boolean; highlight: Set<number>; highlightGt: Set<number>; tags?: Map<number, string> }

/** Draw tracks (and ground truth) of frame ``f`` in image coordinates scaled by ``s``. */
export function drawFrame(ctx: CanvasRenderingContext2D, index: TrackIndex, f: number, s: number, o: DrawOpts,
  gt?: [number, number, number, number, number, number, number][], names?: string[] | null) {
  const focus = o.highlight.size > 0 || o.highlightGt.size > 0;
  if (o.gt && gt) {
    ctx.setLineDash([5, 4]);
    for (const [id, x1, y1, x2, y2, , flag] of gt) {
      if (flag === 0) continue;
      const on = o.highlightGt.has(id);
      ctx.strokeStyle = on ? "#ffffff" : "rgba(255,255,255,0.55)";
      ctx.lineWidth = on ? 3 : 1.5;
      ctx.strokeRect(x1 * s, y1 * s, (x2 - x1) * s, (y2 - y1) * s);
      if (o.ids || on) label(ctx, `GT ${id}`, x1 * s, (y2 * s) + 12, "rgba(0,0,0,0.6)", "#fff");
    }
    ctx.setLineDash([]);
  }
  for (const row of index.at(f)) {
    const [id, x1, y1, x2, y2, score, cls, state] = row;
    if (state !== "t" && !o.lost) continue;
    const color = trackColor(id);
    const dim = focus && !o.highlight.has(id);
    ctx.globalAlpha = dim ? 0.3 : 1;
    if (o.trails) {
      const pts = index.trail(id, f, o.trailLength);
      if (pts.length > 1) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s)));
        ctx.stroke();
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = o.highlight.has(id) ? 4 : 2;
    if (state !== "t") ctx.setLineDash([3, 3]);
    ctx.strokeRect(x1 * s, y1 * s, (x2 - x1) * s, (y2 - y1) * s);
    ctx.setLineDash([]);
    const text = [o.ids ? `#${id}` : "", names?.[cls] ?? "", o.scores && state === "t" ? score.toFixed(2) : "", state !== "t" ? "lost" : "", o.tags?.get(id) ?? ""].filter(Boolean).join(" ");
    if (text) label(ctx, text, x1 * s, y1 * s - 3, color, "#000");
    ctx.globalAlpha = 1;
  }
}

function label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, bg: string, fg: string) {
  ctx.font = "12px ui-sans-serif, system-ui";
  const w = ctx.measureText(text).width + 6;
  const top = Math.max(0, y - 13);
  ctx.fillStyle = bg;
  ctx.fillRect(x, top, w, 15);
  ctx.fillStyle = fg;
  ctx.fillText(text, x + 3, top + 11.5);
}

export interface PoseDrawOpts { edges: [number, number][]; minScore: number; highlight: Set<number>; points: boolean }

/** Skeletons of frame rows in image coordinates scaled by ``s``, each in its track's colour. Points below
 * ``minScore`` and their edges are left out (as in the server's video); lost tracks have no keypoints. */
export function drawPoses(ctx: CanvasRenderingContext2D, rows: PoseRow[] | undefined, s: number, o: PoseDrawOpts) {
  if (!rows) return;
  const focus = o.highlight.size > 0;
  for (const [id, , kps] of rows) {
    if (!kps) continue;
    const n = Math.floor(kps.length / 3);
    const ok = (j: number) => j < n && Number.isFinite(kps[3 * j]) && Number.isFinite(kps[3 * j + 1]) && kps[3 * j + 2] >= o.minScore;
    const color = trackColor(id);
    ctx.globalAlpha = focus && !o.highlight.has(id) ? 0.3 : 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = o.highlight.has(id) ? 3 : 2;
    for (const [a, b] of o.edges) {
      if (!ok(a) || !ok(b)) continue;
      ctx.beginPath();
      ctx.moveTo(kps[3 * a] * s, kps[3 * a + 1] * s);
      ctx.lineTo(kps[3 * b] * s, kps[3 * b + 1] * s);
      ctx.stroke();
    }
    if (o.points) {
      for (let j = 0; j < n; j++) {
        if (!ok(j)) continue;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(kps[3 * j] * s, kps[3 * j + 1] * s, Math.max(2.5, s * 1.6), 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = "#000";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.strokeStyle = color;
      }
    }
    ctx.globalAlpha = 1;
  }
}

/** The track whose box on frame ``f`` contains the point (image coordinates); the smallest box wins. */
export function trackAt(index: TrackIndex, f: number, x: number, y: number, lost = false): number | null {
  let best: number | null = null;
  let area = Infinity;
  for (const [id, x1, y1, x2, y2, , , state] of index.at(f)) {
    if (state !== "t" && !lost) continue;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2 && (x2 - x1) * (y2 - y1) < area) {
      best = id;
      area = (x2 - x1) * (y2 - y1);
    }
  }
  return best;
}
