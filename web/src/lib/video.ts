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

// ------------------------------------------------------------------ track editing (merge, split, ranges, ID fixes)
// Every operation keeps what is shown on the frames it does not mean to change: before keys are moved,
// keyframes are pinned at the edges of the change (with the interpolated box) so that no interpolation
// reaches across it.

/** The track's shape on `frame` as a keyframe (the stored one, or the interpolated box with the review
 *  state of the keyframe before it), or null where the track is not visible. */
export function keyAt(anns: Ann[], track: number, frame: number): Ann | null {
  const s = shapesAt(anns, frame).find((x) => x.ann.track_id === track);
  if (!s) return null;
  if (s.index >= 0) return anns[s.index];
  const ids = tracks(anns).get(track) ?? [];
  const prev = [...ids].reverse().map((i) => anns[i]).find((a) => frameOf(a) <= frame);
  return { ...s.ann, source: prev?.source ?? "manual", status: prev?.status ?? "accepted", flag: "" };
}

/** Store the interpolated box as a keyframe on `frame` (nothing changes on screen). */
export function pinKey(anns: Ann[], track: number, frame: number): Ann[] {
  if (frame < 0 || anns.some((a) => a.track_id === track && frameOf(a) === frame && a.shape_type !== "tag")) return anns;
  const k = keyAt(anns, track, frame);
  return k ? [...anns, { ...k, id: undefined, frame, track_id: track }] : anns;
}

/** Frames a track covers: from each visible keyframe to the next keyframe (its last keyframe covers only itself). */
export function coverage(anns: Ann[], track: number, byTrack = tracks(anns)): Set<number> {
  const ids = byTrack.get(track) ?? [];
  const out = new Set<number>();
  ids.forEach((i, k) => {
    if (isOutside(anns[i])) return;
    const end = k + 1 < ids.length ? frameOf(anns[ids[k + 1]]) : frameOf(anns[i]) + 1;
    for (let f = frameOf(anns[i]); f < end; f++) out.add(f);
  });
  return out;
}

/** Frames on which both tracks have a box (what blocks a merge). */
export function overlap(anns: Ann[], a: number, b: number): number[] {
  const ca = coverage(anns, a);
  return [...coverage(anns, b)].filter((f) => ca.has(f)).sort((x, y) => x - y);
}

export class TrackConflict extends Error {
  constructor(public frames: number[]) {
    super(`both tracks have a box on ${frames.length} frame(s), first ${frames[0]}`);
  }
}

/** Merge track `other` into `keep`: one object, one id. Refused when both have a box on the same frame. */
export function mergeTracks(anns: Ann[], keep: number, other: number): Ann[] {
  if (keep === other) return anns;
  const both = overlap(anns, keep, other);
  if (both.length) throw new TrackConflict(both);
  const ka = coverage(anns, keep), kb = coverage(anns, other);
  // an end marker of one track on a frame the other covers would hide the merged track there: it goes,
  // after pinning the frame before it so that the box does not start sliding towards the other track
  const drop = (a: Ann) => isOutside(a) && ((a.track_id === keep && kb.has(frameOf(a))) || (a.track_id === other && ka.has(frameOf(a))));
  let pinned = anns;
  for (const a of anns.filter(drop)) pinned = pinKey(pinned, a.track_id!, frameOf(a) - 1);
  const merged = pinned.filter((a) => !drop(a)).map((a) => (a.track_id === other ? { ...a, track_id: keep } : a));
  const seen = new Set<number>(); // both tracks may end on the same frame: one end marker is enough
  return merged.filter((a) => {
    if (a.track_id !== keep || !isOutside(a)) return true;
    if (seen.has(frameOf(a))) return false;
    seen.add(frameOf(a));
    return true;
  });
}

/** Give a track another id; an id in use means merging into that track. */
export function setTrackId(anns: Ann[], from: number, to: number): Ann[] {
  if (!Number.isInteger(to) || to < 1) throw new Error("a track id is a positive whole number");
  if (from === to) return anns;
  if (tracks(anns).has(to)) return mergeTracks(anns, to, from);
  return anns.map((a) => (a.track_id === from ? { ...a, track_id: to } : a));
}

/** Split a track on `frame`: from there on it is a new track (`newId`). */
export function splitTrack(anns: Ann[], track: number, frame: number, newId: number): Ann[] {
  let out = pinKey(pinKey(anns, track, frame - 1), track, frame);
  const visibleBefore = keyAt(out, track, frame - 1);
  out = out.map((a) => (a.track_id === track && frameOf(a) >= frame ? { ...a, track_id: newId } : a));
  if (visibleBefore) out = [...out, { ...visibleBefore, id: undefined, frame, track_id: track, attributes: { ...visibleBefore.attributes, [OUTSIDE]: true } }];
  return out;
}

/** Delete a track on frames `from`..`to` (inclusive); it stays as it was before and after. */
export function deleteRange(anns: Ann[], track: number, from: number, to: number): Ann[] {
  if (to < from) [from, to] = [to, from];
  let out = pinKey(pinKey(anns, track, from - 1), track, to + 1);
  const before = keyAt(out, track, from - 1);
  out = out.filter((a) => !(a.track_id === track && frameOf(a) >= from && frameOf(a) <= to));
  if (before) out = [...out, { ...before, id: undefined, frame: from, track_id: track, attributes: { ...before.attributes, [OUTSIDE]: true } }];
  return out;
}

/** Fix an ID switch: from `frame` on, tracks `a` and `b` trade ids. */
export function swapFrom(anns: Ann[], a: number, b: number, frame: number): Ann[] {
  let out = anns;
  for (const t of [a, b]) out = pinKey(pinKey(out, t, frame - 1), t, frame);
  const visibleBefore = [a, b].map((t) => keyAt(out, t, frame - 1));
  out = out.map((x) => (frameOf(x) >= frame && (x.track_id === a || x.track_id === b) ? { ...x, track_id: x.track_id === a ? b : a } : x));
  // a track that takes over nothing on `frame` (the other had ended or was in a gap) ends there: else its
  // last box would hold, or slide towards the other track's next box, over frames that were not its own
  [a, b].forEach((t, k) => {
    const v = visibleBefore[k];
    if (v && !out.some((x) => x.track_id === t && frameOf(x) === frame && x.shape_type !== "tag"))
      out = [...out, { ...v, id: undefined, frame, track_id: t, attributes: { ...v.attributes, [OUTSIDE]: true } }];
  });
  return out;
}

/** Accept (or reject: delete) the pending keyframes of a track; manual and accepted ones stay. */
export function reviewTrack(anns: Ann[], track: number, accept: boolean): Ann[] {
  if (accept) return anns.map((a) => (a.track_id === track && a.status === "pending" ? { ...a, status: "accepted", flag: "" } : a));
  const kept = anns.filter((a) => !(a.track_id === track && a.status === "pending"));
  // end markers alone are not a track
  return kept.some((a) => a.track_id === track && !isOutside(a)) ? kept : kept.filter((a) => a.track_id !== track);
}

/** Path of a track's bottom centres (where the object stands) over the last `length` frames up to `frame`, from its keyframes. */
export function trackTrail(anns: Ann[], track: number, frame: number, length: number, byTrack = tracks(anns)): [number, number][] {
  const ids = byTrack.get(track) ?? [];
  const pts: [number, number][] = [];
  const centre = (g: number[], shape: string): [number, number] => {
    if (shape !== "polygon") return [g[0] + g[2] / 2, g[1] + g[3]];
    let x = 0, y = -Infinity;
    for (let i = 0; i < g.length; i += 2) { x += g[i]; y = Math.max(y, g[i + 1]); }
    return [x / (g.length / 2), y];
  };
  const lo = frame - length;
  for (let k = 0; k < ids.length; k++) {
    const a = anns[ids[k]];
    const f = frameOf(a);
    if (f > frame) break;
    if (isOutside(a)) { if (f > lo) pts.length = 0; continue; }
    const next = ids[k + 1] != null ? anns[ids[k + 1]] : null;
    if (f >= lo) pts.push(centre(a.geometry, a.shape_type));
    else if (next && frameOf(next) > lo && !isOutside(next) && next.geometry.length === a.geometry.length) {
      // the trail starts between two keyframes: the interpolated point at its start
      const g = lerp(a.geometry, next.geometry, (lo - f) / (frameOf(next) - f));
      pts.push(centre(g, a.shape_type));
    }
  }
  const here = shapesAt(anns, frame, byTrack).find((x) => x.ann.track_id === track);
  if (here && here.index < 0) pts.push(centre(here.ann.geometry, here.ann.shape_type));
  return pts;
}
