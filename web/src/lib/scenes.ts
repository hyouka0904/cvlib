// Scenes and 3-D files (cvlib/server/scenes_api.py).
import { ApiError, post, request, type Job } from "./api";

export type Split = "train" | "test" | "unused";
export interface SceneRow { name: string; views: number; train?: number; test?: number; unused?: number; source?: string; created?: number; error: string | null; snapshots: Snapshot[] }
export interface Snapshot { name: string; file: string; hash: string; created: number; train: number; test: number; unused: number }
export interface SceneView { name: string; split: Split; camera: number; R: number[][]; t: number[]; center: number[] }
export interface SceneCamera { width: number; height: number; fx: number; fy: number; cx: number; cy: number; distorted: boolean; fisheye: boolean }
export interface Scene {
  name: string; views: SceneView[]; cameras: SceneCamera[]; points: number; train: number; test: number; unused: number; sizes: [number, number][];
  source: string; notes: string[]; unit: string; hash: string | null; file: string; center: number[]; radius: number; snapshots: Snapshot[]; mesh: string | null;
}
export interface SceneCheck { verdict: "ok" | "bad" | "unsure"; text: string; advice: string[] }
export interface ColmapStatus { available: boolean; with: string | null; path: string | null; how: string | null }
export interface EstimateSpec { source: string; name?: string; frames?: number; matching?: string; camera?: string; one_camera?: boolean; every?: number; unit?: string }

/** A 3-D file: on this computer, or written by a job. */
export type Source = { path: string } | { job: number; file: string };
export const sourceName = (s: Source) => ("path" in s ? s.path : s.file).split(/[\\/]/).pop() ?? "";
const query = (s: Source) => new URLSearchParams("path" in s ? { path: s.path } : { job: String(s.job), file: s.file });
export const is3d = (name: string) => /\.(ply|obj|glb|gltf)$/i.test(name);

/** What /3d?… shows: `path=…` or `job=1:mesh.ply`, each at most twice. */
export function sourcesOf(p: URLSearchParams): Source[] {
  return [...p.entries()].flatMap(([k, v]): Source[] => {
    if (k === "path" && v) return [{ path: v }];
    const m = k === "job" ? /^(\d+):(.+)$/.exec(v) : null;
    return m ? [{ job: Number(m[1]), file: m[2] }] : [];
  }).slice(0, 2);
}
export const viewerUrl = (...s: Source[]) => `/3d?${new URLSearchParams(s.map((x) => ("path" in x ? ["path", x.path] : ["job", `${x.job}:${x.file}`])))}`;

const at = (name: string, more = "") => `/scenes/${encodeURIComponent(name)}${more}`;
const snap = (s?: string) => (s ? `snapshot=${encodeURIComponent(s)}` : "");

async function bytes(url: string): Promise<ArrayBuffer> {
  const res = await fetch(`/api${url}`);
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { detail?: unknown };
    throw new ApiError(res.status, typeof body.detail === "string" ? body.detail : res.statusText);
  }
  return res.arrayBuffer();
}

const put = (body: unknown) => ({ method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

export const scenesApi = {
  list: () => request<SceneRow[]>("/scenes"),
  get: (name: string, s?: string) => request<Scene>(at(name, `?${snap(s)}`)),
  add: (body: { source: string; name?: string; images?: string; every?: number | null; copy_photos?: boolean; unit?: string }) => post<Scene>("/scenes", body),
  practice: () => post<Scene>("/scenes/practice", {}),
  colmap: () => request<ColmapStatus>("/colmap"),
  estimate: (spec: EstimateSpec) => post<Job>("/scenes/estimate", { spec }),
  remove: (name: string) => request<unknown>(at(name), { method: "DELETE" }),
  check: (name: string, s?: string) => request<SceneCheck>(at(name, `/check?${snap(s)}`)),
  split: (name: string, body: { every?: number; test?: string[]; unused?: string[] }) => request<Scene>(at(name, "/split"), put(body)),
  snapshot: (name: string) => post<Scene>(at(name, "/snapshots"), {}),
  exportTo: (name: string, body: { out: string; format: string; undistort: boolean; snapshot?: string | null }) => post<{ path: string }>(at(name, "/export"), body),
  photo: (name: string, view: string, o: { points?: boolean; size?: number; snapshot?: string } = {}) =>
    `/api${at(name, `/photo?view=${encodeURIComponent(view)}&points=${o.points ? "true" : "false"}&size=${o.size ?? 0}&${snap(o.snapshot)}`)}`,
  points: async (name: string, s?: string) => unpack(await bytes(at(name, `/points?${snap(s)}`))),
  shape: async (s: Source) => unpack(await bytes(`/shape?${query(s)}`)),
  raw: (s: Source) => bytes(`/shape/raw?${query(s)}`),
};

// ------------------------------------------------------------------ the format of cvlib/scene/viewer.py
export interface Packed {
  kind: "points" | "mesh" | "splats"; name: string; count: number; total: number; shown: "all" | "part" | "surface points"; note: string;
  center: [number, number, number]; radius: number;
  position: Float32Array; color?: Uint8Array; index?: Uint32Array; covariance?: Float32Array;
}

export function unpack(data: ArrayBuffer): Packed {
  const view = new DataView(data);
  if (data.byteLength < 8 || view.getUint32(0, false) !== 0x43565331) throw new Error("not a 3-D file of cvlib");
  const n = view.getUint32(4, true);
  const { arrays, ...head } = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 8, n))) as Packed & { arrays: Record<string, [string, number, number]> };
  const get = (k: string) => {
    if (!arrays[k]) return undefined;
    const [type, offset, size] = arrays[k];
    const Kind = type === "f4" ? Float32Array : type === "u4" ? Uint32Array : Uint8Array;
    return new Kind(data, 8 + n + offset, size);
  };
  return { ...head, position: get("position") as Float32Array, color: get("color") as Uint8Array | undefined, index: get("index") as Uint32Array | undefined, covariance: get("covariance") as Float32Array | undefined };
}

/** The splats from far to near as seen along `d` (a counting sort: exact enough to blend, and quick). */
export function farToNear(position: Float32Array, d: readonly [number, number, number], order: Uint32Array): Uint32Array {
  const n = order.length, bins = 65536;
  const depth = new Float32Array(n);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const z = position[3 * i] * d[0] + position[3 * i + 1] * d[1] + position[3 * i + 2] * d[2];
    depth[i] = z;
    if (z < lo) lo = z;
    if (z > hi) hi = z;
  }
  const k = hi > lo ? (bins - 1) / (hi - lo) : 0;
  const at = new Uint32Array(bins + 1);
  const bin = new Uint16Array(n);
  for (let i = 0; i < n; i++) { bin[i] = (hi - depth[i]) * k; at[bin[i] + 1]++; }
  for (let b = 0; b < bins; b++) at[b + 1] += at[b];
  for (let i = 0; i < n; i++) order[at[bin[i]]++] = i;
  return order;
}

/** Where up is in a scene: against the mean downward axis of its cameras. */
export function upOf(views: SceneView[]): [number, number, number] {
  const s = [0, 0, 0];
  views.forEach((v) => v.R[1].forEach((x, i) => { s[i] -= x; }));
  const n = Math.hypot(...s);
  return n > 1e-6 * Math.max(1, views.length) ? [s[0] / n, s[1] / n, s[2] / n] : [0, 1, 0];
}

/** The outline of a camera as pairs of points: its picture at a distance, and lines to its corners. */
export function frustum(v: SceneView, c: SceneCamera, size: number): number[] {
  const corner = (x: number, y: number) => {
    const p = [((x - c.cx) / c.fx) * size, ((y - c.cy) / c.fy) * size, size];
    return [0, 1, 2].map((i) => v.center[i] + v.R[0][i] * p[0] + v.R[1][i] * p[1] + v.R[2][i] * p[2]);
  };
  // the angle of a fisheye goes beyond any flat picture
  const m = c.fisheye ? 0.5 * Math.min(1, c.fx / c.width, c.fy / c.height) : 0;
  const [x0, x1, y0, y1] = m ? [c.cx - m * c.width, c.cx + m * c.width, c.cy - m * c.height, c.cy + m * c.height] : [0, c.width, 0, c.height];
  const q = [corner(x0, y0), corner(x1, y0), corner(x1, y1), corner(x0, y1)];
  const top = corner((x0 + x1) / 2, y0 - 0.25 * (y1 - y0));
  return [...q.flatMap((p, i) => [...v.center, ...p, ...p, ...q[(i + 1) % 4]]), ...q[0], ...top, ...top, ...q[1]];
}
