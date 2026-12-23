// Frames of a video with object masks (cvlib/annotate/videomask.py).
import type { MaskFrames } from "./annotate";
import { histogram } from "./semseg";

type Frame = MaskFrames["frames"][number];
export interface Span { state: Frame["state"]; from: number; to: number } // both included

/** Neighbouring frames of one state joined: a long video has few spans however many frames it has. */
export function spans(frames: Frame[]): Span[] {
  const out: Span[] = [];
  for (const f of frames) {
    const last = out[out.length - 1];
    if (last && last.state === f.state && last.to === f.frame - 1) last.to = f.frame;
    else out.push({ state: f.state, from: f.frame, to: f.frame });
  }
  return out;
}

/** The next frame of a state after ``frame`` (or before it, with ``dir`` -1). */
export function nextOf(frames: Frame[], state: Frame["state"], frame: number, dir: 1 | -1 = 1): number | null {
  const hits = frames.filter((f) => f.state === state && (f.frame - frame) * dir > 0).map((f) => f.frame);
  return hits.length ? (dir > 0 ? hits[0] : hits[hits.length - 1]) : null;
}

/** The colour of an object, as hex (hues far apart for neighbouring numbers). */
export function objectColor(n: number): string {
  const h = (n * 47) % 360, l = 0.62, a = 1 - l;
  const f = (k: number) => { const v = (k + h / 30) % 12; return Math.round(255 * (l - a * Math.max(-1, Math.min(v - 3, 9 - v, 1)))).toString(16).padStart(2, "0"); };
  return `#${f(0)}${f(8)}${f(4)}`;
}

/** Object numbers of the video: the ones on stored frames, on the open frame, and one that was just added. */
export function objectList(stored: number[], mask: Uint8Array | null, extra: number | null): number[] {
  const out = new Set(stored);
  if (mask) histogram(mask).forEach((n, v) => { if (n && v) out.add(v); });
  if (extra) out.add(extra);
  return [...out].sort((a, b) => a - b);
}
