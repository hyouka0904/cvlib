/** Keypoint projects: skeletons and the per-point editing rules of keypoint instances.
 *
 * Coordinates are continuous image pixels ((0, 0) is the top-left corner of the image; pixel centres at +0.5),
 * as the server stores them. An instance is an annotation ``{shape_type: "keypoints", geometry: [x, y, w, h],
 * attributes: {keypoints: [x, y, v] * K, kp_state: K states, kp_conf: K confidences}}`` with COCO visibility
 * ``v`` (0 not labelled, 1 occluded with coordinates, 2 visible) and a state per point: "" confirmed, "manual" a
 * corrected prediction, "pending" a prediction to review, "rejected" a rejected prediction (pre-labelling leaves
 * it alone). Model confidence never changes visibility. */

import type { Ann } from "./annotate";

export interface Skeleton {
  name?: string;
  keypoints: string[];
  edges: [number, number][];
  flip_pairs: [number, number][];
  sigmas?: number[] | null;
}
export type KpState = "" | "manual" | "pending" | "rejected";
export type Visibility = 0 | 1 | 2;
export interface KpAttrs { keypoints: number[]; kp_state: KpState[]; kp_conf: (number | null)[] }
export interface KpPoint { x: number; y: number; v: Visibility; state: KpState; conf: number | null }

export function blankAttrs(k: number): KpAttrs {
  return { keypoints: new Array(3 * k).fill(0), kp_state: new Array(k).fill(""), kp_conf: new Array(k).fill(null) };
}

/** The attributes of an instance padded / cut to ``k`` points (a missing list reads as unlabelled points). */
export function attrsOf(a: Pick<Ann, "attributes">, k: number): KpAttrs {
  const src = (a.attributes ?? {}) as Partial<KpAttrs>;
  const b = blankAttrs(k);
  const kp = Array.isArray(src.keypoints) ? src.keypoints : [];
  for (let i = 0; i < 3 * k && i < kp.length; i++) b.keypoints[i] = Number(kp[i]) || 0;
  for (let i = 0; i < k; i++) {
    b.kp_state[i] = (src.kp_state?.[i] ?? "") as KpState;
    b.kp_conf[i] = src.kp_conf?.[i] ?? null;
  }
  return b;
}

export function points(attrs: KpAttrs): KpPoint[] {
  return attrs.kp_state.map((state, i) => ({
    x: attrs.keypoints[3 * i], y: attrs.keypoints[3 * i + 1], v: attrs.keypoints[3 * i + 2] as Visibility, state, conf: attrs.kp_conf[i],
  }));
}

const copy = (a: KpAttrs): KpAttrs => ({ keypoints: [...a.keypoints], kp_state: [...a.kp_state], kp_conf: [...a.kp_conf] });
const round = (v: number) => Math.round(v * 1000) / 1000;

/** Place or move point ``i``. A moved prediction becomes a correction ("manual", confirmed); anything else is
 * confirmed (""). A new point is visible; a moved one keeps its visibility. */
export function setPoint(a: KpAttrs, i: number, x: number, y: number): KpAttrs {
  const n = copy(a);
  const v = n.keypoints[3 * i + 2] || 2;
  n.keypoints.splice(3 * i, 3, round(x), round(y), v);
  n.kp_state[i] = a.kp_state[i] === "pending" || a.kp_state[i] === "manual" ? "manual" : "";
  return n;
}

/** Visible ↔ occluded (an unlabelled point stays unlabelled). Reviewing a prediction this way confirms it. */
export function toggleVisibility(a: KpAttrs, i: number): KpAttrs {
  const v = a.keypoints[3 * i + 2];
  if (!v) return a;
  const n = copy(a);
  n.keypoints[3 * i + 2] = v === 2 ? 1 : 2;
  if (n.kp_state[i] === "pending") n.kp_state[i] = "manual";
  return n;
}

/** An instance to start from on another frame: the placed points as predictions to check, without a confidence. */
export function asPending(a: KpAttrs): KpAttrs {
  const n = copy(a);
  n.kp_state = a.kp_state.map((s, i) => (a.keypoints[3 * i + 2] > 0 ? "pending" : s === "pending" ? "" : s));
  n.kp_conf = a.kp_conf.map(() => null);
  return n;
}

/** Remove point ``i`` (unlabelled). Removing a prediction rejects it, so a rerun of pre-labelling keeps it out. */
export function clearPoint(a: KpAttrs, i: number): KpAttrs {
  const n = copy(a);
  n.kp_state[i] = a.kp_state[i] === "pending" ? "rejected" : "";
  n.keypoints.splice(3 * i, 3, 0, 0, 0);
  return n;
}

export function acceptPoint(a: KpAttrs, i: number): KpAttrs {
  if (a.kp_state[i] !== "pending") return a;
  const n = copy(a);
  n.kp_state[i] = "";
  return n;
}

export const rejectPoint = (a: KpAttrs, i: number): KpAttrs => (a.kp_state[i] === "pending" ? clearPoint(a, i) : a);

/** Accept or reject every pending point of an instance whose confidence is at least ``minConf``. */
export function resolveAll(a: KpAttrs, accept: boolean, minConf = 0): KpAttrs {
  let n = a;
  a.kp_state.forEach((s, i) => {
    if (s === "pending" && (a.kp_conf[i] ?? 1) >= minConf) n = accept ? acceptPoint(n, i) : rejectPoint(n, i);
  });
  return n;
}

export const pendingPoints = (a: KpAttrs) => a.kp_state.filter((s) => s === "pending").length;

/** The next point to place after ``from``: unlabelled and not rejected (``null`` when all are placed). */
export function nextFree(a: KpAttrs, from = -1): number | null {
  const k = a.kp_state.length;
  for (let d = 1; d <= k; d++) {
    const i = (from + d + k) % k;
    if (!a.keypoints[3 * i + 2] && a.kp_state[i] !== "rejected") return i;
  }
  return null;
}

/** Whether an instance counts for training: at least one confirmed labelled point. */
export function usable(a: KpAttrs): boolean {
  return a.kp_state.some((s, i) => (s === "" || s === "manual") && a.keypoints[3 * i + 2] > 0);
}

/** ``left_x`` / ``right_x`` (also ``l_`` / ``r_`` and ``*_left`` / ``*_right``) pairs, as the server finds them. */
export function flipPairsByName(names: string[]): [number, number][] {
  const idx = new Map(names.map((n, i) => [n, i]));
  const out: [number, number][] = [];
  names.forEach((n, i) => {
    for (const [a, b] of [["left_", "right_"], ["l_", "r_"]]) {
      if (n.startsWith(a) && idx.has(b + n.slice(a.length))) out.push([i, idx.get(b + n.slice(a.length))!]);
    }
    if (n.endsWith("_left") && idx.has(n.slice(0, -5) + "_right")) out.push([i, idx.get(n.slice(0, -5) + "_right")!]);
  });
  return out;
}

/** Problems that make the server refuse a skeleton (it checks again). */
export function skeletonErrors(s: Skeleton): string[] {
  const k = s.keypoints.length;
  const errs: string[] = [];
  if (!k) errs.push("a skeleton needs at least one keypoint");
  const dup = [...new Set(s.keypoints.filter((n, i) => s.keypoints.indexOf(n) !== i))];
  if (dup.length) errs.push(`keypoint names repeat: ${dup.join(", ")}`);
  if (s.keypoints.some((n) => !n.trim())) errs.push("every keypoint needs a name");
  for (const [what, pairs] of [["edge", s.edges], ["flip pair", s.flip_pairs]] as const) {
    for (const [a, b] of pairs) {
      if (a < 0 || b < 0 || a >= k || b >= k) errs.push(`${what} [${a}, ${b}] refers to a keypoint outside 0..${k - 1}`);
      else if (a === b) errs.push(`${what} [${a}, ${b}] joins a keypoint to itself`);
    }
  }
  const used = s.flip_pairs.flat();
  if (new Set(used).size !== used.length) errs.push("a keypoint is in two flip pairs");
  if (s.sigmas && s.sigmas.length !== k) errs.push(`sigmas has ${s.sigmas.length} values but the skeleton has ${k} keypoints`);
  return errs;
}

/** Edits the server refuses once a project has instances: points moving to another position or removed. */
export function editErrors(old: Skeleton, next: Skeleton): string[] {
  const errs: string[] = [];
  old.keypoints.forEach((n, i) => {
    const j = next.keypoints.indexOf(n);
    if (j >= 0 && j !== i) errs.push(`'${n}' would move from #${i} to #${j}`);
  });
  if (next.keypoints.length < old.keypoints.length) errs.push(`${old.keypoints.slice(next.keypoints.length).join(", ")} would be removed`);
  return errs;
}

/** "a-b, b-c" with keypoint names or 1-based numbers -> 0-based pairs; unknown names are reported. Names may
 * contain the separator themselves ("left-eye - right-eye"): every split is tried and the first whose two sides
 * are both keypoints wins. */
export function parsePairs(text: string, names: string[]): { pairs: [number, number][]; unknown: string[] } {
  const pairs: [number, number][] = [];
  const unknown: string[] = [];
  const find = (tok: string) => {
    const t = tok.trim();
    const i = names.indexOf(t);
    if (i >= 0) return i;
    if (/^\d+$/.test(t) && Number(t) >= 1 && Number(t) <= names.length) return Number(t) - 1;
    return -1;
  };
  for (const raw of text.split(/[,\n;]/)) {
    const part = raw.trim();
    if (!part) continue;
    const cuts = [...part.matchAll(/-|–|↔/g)].map((m) => m.index!);
    let found: [number, number] | null = null;
    for (const c of cuts) {
      const a = find(part.slice(0, c)), b = find(part.slice(c + 1));
      if (a >= 0 && b >= 0) { found = [a, b]; break; }
    }
    if (found) pairs.push(found);
    else if (cuts.length === 1) { // one separator: name whichever side is unknown
      for (const side of [part.slice(0, cuts[0]), part.slice(cuts[0] + 1)]) if (find(side) < 0) unknown.push(side.trim() || part);
    } else unknown.push(part);
  }
  return { pairs, unknown };
}

export const formatPairs = (pairs: [number, number][], names: string[]) =>
  pairs.map(([a, b]) => `${names[a] ?? a + 1}-${names[b] ?? b + 1}`).join(", ");

/** Distinct colours per keypoint index (BGR order is the server's; these are CSS colours). */
const KP_COLORS = ["#ffffff", "#e64545", "#3d7ce6", "#3fc44f", "#e6d23d", "#c83cc8", "#ff8c00", "#00c8ff", "#78ff78", "#b47a3c"];
export const kpColor = (i: number) => KP_COLORS[i % KP_COLORS.length];
