// Keyframe tracks of video items, the same model as cvlib/annotate/video.py: only keyframes are stored;
// a box moves linearly between keyframes and holds after the last one; a keyframe whose attributes hold
// `_outside: true` ends the track until a later keyframe brings it back.
import type { Ann } from "./annotate";

export const OUTSIDE = "_outside";
export const isOutside = (a: Ann) => Boolean(a.attributes?.[OUTSIDE]);
const frameOf = (a: Ann) => a.frame ?? 0;

/** A shape on the current frame: the annotation to draw and, when it is stored, its index in `anns`. */
export interface Shown { ann: Ann; index: number; key: string }

export function tracks(anns: Ann[]): Map<number, number[]> {
  const out = new Map<number, number[]>();
  anns.forEach((a, i) => {
    if (a.track_id != null && a.shape_type !== "tag") out.set(a.track_id, [...(out.get(a.track_id) ?? []), i]);
  });
  for (const ids of out.values()) ids.sort((x, y) => frameOf(anns[x]) - frameOf(anns[y]));
  return out;
}

const lerp = (a: number[], b: number[], t: number) => a.map((v, i) => Math.round((v + (b[i] - v) * t) * 100) / 100);

/** The shapes visible on `frame`, in track order; untracked shapes show on their own frame only. */
export function shapesAt(anns: Ann[], frame: number, byTrack = tracks(anns)): Shown[] {
  const out: Shown[] = [];
  anns.forEach((a, i) => {
    if (a.track_id == null && a.shape_type !== "tag" && frameOf(a) === frame) out.push({ ann: a, index: i, key: `i:${i}` });
  });
  for (const [track, ids] of byTrack) {
    let prev = -1, next = -1;
    for (const i of ids) {
      if (frameOf(anns[i]) <= frame) prev = i;
      else { next = i; break; }
    }
    if (prev < 0 || isOutside(anns[prev])) continue;
    const p = anns[prev];
    if (frameOf(p) === frame) { out.push({ ann: p, index: prev, key: `t:${track}` }); continue; }
    let geometry = p.geometry;
    if (next >= 0 && !isOutside(anns[next]) && anns[next].geometry.length === p.geometry.length) {
      const n = anns[next];
      geometry = lerp(p.geometry, n.geometry, (frame - frameOf(p)) / (frameOf(n) - frameOf(p)));
    }
    out.push({ ann: { ...p, id: undefined, frame, geometry, source: "interpolated", flag: "" }, index: -1, key: `t:${track}` });
  }
  return out;
}

export const nextTrackId = (anns: Ann[]) => anns.reduce((m, a) => Math.max(m, a.track_id ?? 0), 0) + 1;

/** Set (or create from `base`) the keyframe of `track` on `frame`. */
export function setKey(anns: Ann[], track: number, frame: number, patch: Partial<Ann>, base?: Ann): Ann[] {
  const i = anns.findIndex((a) => a.track_id === track && frameOf(a) === frame && a.shape_type !== "tag");
  if (i >= 0) return anns.map((a, j) => (j === i ? { ...a, ...patch } : a));
  if (!base) return anns;
  return [...anns, { ...base, id: undefined, source: "manual", ...patch, track_id: track, frame }];
}

/** End a track on `frame`: the object is out of view from here until a later keyframe. */
export function endTrack(anns: Ann[], track: number, frame: number, base: Ann): Ann[] {
  return setKey(anns, track, frame, { attributes: { ...base.attributes, [OUTSIDE]: true } }, base);
}

export const removeTrack = (anns: Ann[], track: number) => anns.filter((a) => a.track_id !== track);
export const removeKey = (anns: Ann[], track: number, frame: number) =>
  anns.filter((a) => !(a.track_id === track && frameOf(a) === frame));
export const relabelTrack = (anns: Ann[], track: number, label_id: number) =>
  anns.map((a) => (a.track_id === track ? { ...a, label_id } : a));

/** Keyframes of a track, and the frame ranges it is visible in (end exclusive). */
export function trackSpans(anns: Ann[], track: number, frames: number): { keys: number[]; spans: [number, number][]; outs: number[] } {
  const ids = tracks(anns).get(track) ?? [];
  const keys = ids.map((i) => frameOf(anns[i]));
  const spans: [number, number][] = [];
  const outs: number[] = [];
  ids.forEach((i, k) => {
    if (isOutside(anns[i])) { outs.push(frameOf(anns[i])); return; }
    const end = k + 1 < ids.length ? frameOf(anns[ids[k + 1]]) : frames;
    const last = spans[spans.length - 1];
    if (last && last[1] === frameOf(anns[i])) last[1] = end;
    else spans.push([frameOf(anns[i]), end]);
  });
  return { keys, spans, outs };
}

/** All keyframes of the video, or of one track, sorted and unique. */
export function keyFrames(anns: Ann[], track?: number | null): number[] {
  const fs = anns.filter((a) => a.shape_type !== "tag" && (track == null || a.track_id === track)).map(frameOf);
  return [...new Set(fs)].sort((a, b) => a - b);
}

export const fmtTime = (frame: number, fps: number) => {
  const s = frame / (fps || 25);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
};

/** Frames holding a flagged shape (fp / fn from an error analysis), in order. */
export function flagFrames(anns: Ann[]): number[] {
  return [...new Set(anns.filter((a) => a.flag).map((a) => a.frame ?? 0))].sort((x, y) => x - y);
}

/** The next flagged frame after ``frame`` (wrapping around), or null without flags. */
export function nextFlag(anns: Ann[], frame: number): number | null {
  const fs = flagFrames(anns);
  return fs.find((f) => f > frame) ?? fs[0] ?? null;
}
