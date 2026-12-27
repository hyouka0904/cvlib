// Skeleton action recognition: segments of pose tracks (labels, cvlib/annotate/actions.py) and recognised actions
// (cvlib/pipeline/action_nodes.py). Frames are 0-based; start_frame and end_frame both belong to a segment.
import type { Job, Recipe } from "./api";
import type { Label } from "./annotate";

export interface LabelSegment { id: number; source_id: number; track_id: number; start_frame: number; end_frame: number; label_id: number }
export type SourceState = "ok" | "changed" | "missing";
export interface PoseSource {
  id: number; dataset_id: number; job_id: number; node: string; sequence: string; video_path: string; group: string;
  fps: number; frames: number; step: number; state: SourceState; recording?: number; segments?: number;
  finished: boolean; assignee: string; labeled_by: string; reviewed_by: string; settled_with: number | null;
}
export interface ActionWarning { kind: "changed" | "missing" | "recordings" | "class_videos" | "unknown_label" | "same_name" | "short"; seconds?: number; name?: string; count?: number; job?: number; sequence?: string }
export interface ActionOverview {
  sources: PoseSource[]; recordings: number; segments: number;
  classes: { label_id: number; name: string; segments: number; seconds: number; recordings: number }[];
  warnings: ActionWarning[];
}

export type UnknownReason = "low_score" | "not_enough_data" | "no_data" | "too_short" | "alone";
/** A stretch of one track with one result; ``action`` is null when it is unknown (then ``reason`` says why). */
export interface ActionSegment {
  start_frame: number; end_frame: number; start_time: number; end_time: number; class: number | null; action: string | null;
  score: number | null; reason: UnknownReason | null; candidate: string | null; candidate_score: number | null;
  partner?: number | null; // interactions: the other person's track
}
export interface ActionTrack { video: string; sequence: string; track_id: number; name?: string | null; fps: number; first_frame: number; last_frame: number; segments: ActionSegment[] }
export interface ActionRules { threshold: number; window_stride: number; min_duration: number; min_valid: number; max_gap: number; merge: string }
export interface ActionResults {
  node: string; file: string; csv: string; meta_file: string; tracks: ActionTrack[];
  meta: { classes: string[]; rules: ActionRules; sequence: Record<string, number | string>; source: { job: number | null; node: string | null; file: string; sha256: string }; model: { job: number | null; recipe: string } };
}
/** An action recognition job that read a pose job's tracks. */
export interface ActionRun { id: number; name: string; status: Job["status"]; sequence: string | null; stale?: boolean; outputs: { node: string; file: string; csv: string; meta: string }[] }
export interface PoseJob { id: number; name: string; node: string; tracker: string | null; skeleton: string; sequences: { name: string; frames: number; fps: number }[] }

/** The segment that covers frame ``f`` (both ends included). */
export function segmentAt<T extends { start_frame: number; end_frame: number }>(segments: T[] | undefined, f: number): T | undefined {
  return segments?.find((s) => s.start_frame <= f && f <= s.end_frame);
}

/** What to write next to each track on frame ``f``: its recognised action, or ``unknown``. Tracks without a segment
 * on this frame are left out. */
export function actionTags(tracks: ActionTrack[] | undefined, f: number, unknown: string): Map<number, string> {
  const out = new Map<number, string>();
  for (const t of tracks ?? []) {
    const s = segmentAt(t.segments, f);
    if (s) out.set(t.track_id, s.action ?? unknown);
  }
  return out;
}

/** ``1.20–2.40 s``: the last frame lasts until its end, so the end is (end_frame + 1) / fps. */
export const timeRange = (s: { start_frame: number; end_frame: number }, fps: number) =>
  `${(s.start_frame / fps).toFixed(2)}–${((s.end_frame + 1) / fps).toFixed(2)} s`;

export const PALETTE = ["#4fd1c5", "#f6ad55", "#63b3ed", "#fc8181", "#b794f4", "#68d391", "#f687b3", "#faf089"];
/** A class's colour: the project's label of that name, else by its place in the class list. */
export function classColor(name: string | null, classes: string[], labels?: Label[]): string {
  if (name == null) return "var(--line2)";
  return labels?.find((l) => l.name === name)?.color ?? PALETTE[Math.max(0, classes.indexOf(name)) % PALETTE.length];
}

/** The tracking page opened at a track and frame range. */
export function trackingLink(job: number, p: { sequence: string; track?: number; start?: number; end?: number; dataset?: number; actions?: number }): string {
  const q = new URLSearchParams({ seq: p.sequence });
  if (p.track != null) q.set("track", String(p.track));
  if (p.start != null) { q.set("frame", String(p.start)); q.set("start", String(p.start)); }
  if (p.end != null) q.set("end", String(p.end));
  if (p.dataset != null) q.set("dataset", String(p.dataset));
  if (p.actions != null) q.set("actions", String(p.actions));
  return `/tracking/${job}?${q}`;
}

/** Training jobs whose model does ``task`` (a job whose recipe is not in the catalogue stays listed). */
export function trainJobsOf(jobs: Job[] | undefined, recipes: Recipe[] | undefined, task: string): Job[] {
  const taskOf = new Map((recipes ?? []).map((r) => [r.id, r.task ?? "detect"]));
  return (jobs ?? []).filter((j) => j.kind === "train" && (!j.recipe_id || !taskOf.has(j.recipe_id) || taskOf.get(j.recipe_id) === task));
}

export const reasonKey = (r: string | null | undefined) => `act.reason_${r ?? "low_score"}`;
