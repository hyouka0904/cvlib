// Client for the annotation API (cvlib/server/annotate_api.py).
import { ApiError, type Job } from "./api";

export type ItemStatus = "unlabeled" | "in_progress" | "done" | "reviewed";
export const ITEM_STATUSES: ItemStatus[] = ["unlabeled", "in_progress", "done", "reviewed"];
export type AttrType = "bool" | "select" | "text";

export interface AttrDef { name: string; type: AttrType; options?: string[] }
export interface Label { id: number; name: string; color: string; attributes: AttrDef[] }
export interface TagDef { id: number; name: string }

export interface Project {
  id: number;
  name: string;
  task: string;
  labels: Label[];
  tags: TagDef[];
  created_at: number;
  items?: number;
  datasets?: DatasetRow[];
}
export interface DatasetRow { id: number; project_id: number; name: string; created_at: number }
export interface Snapshot { id: number; dataset_id: number; name: string; path: string; val_fraction: number; seed: number; counts: Record<string, { images: number; boxes: number }>; created_at: number }
export interface DatasetInfo extends DatasetRow {
  project: Project;
  status_counts: Record<ItemStatus, number>;
  items: number;
  pending: number;
  errors: number;
  snapshots: Snapshot[];
}
export interface Item {
  id: number;
  dataset_id: number;
  kind: string;
  path: string;
  name: string;
  width: number;
  height: number;
  frames: number;
  fps: number;
  status: ItemStatus;
  n_ann: number;
  n_pending: number;
  fp: number;
  fn: number;
  updated_at: number;
}
export interface Ann {
  id?: number;
  shape_type: "bbox" | "polygon" | "tag";
  geometry: number[];
  label_id: number;
  attributes: Record<string, unknown>;
  source: string;
  status: "pending" | "accepted";
  confidence: number | null;
  flag: string;
  track_id?: number | null;
  frame?: number;
}
export interface Stats {
  labels: { label_id: number; name: string; count: number }[];
  tags: { label_id: number; name: string; count: number }[];
  boxes: number;
  sizes: { small: number; medium: number; large: number };
  size_hist: number[];
  imbalance: { most: string; least: string; ratio: number } | null;
  status_counts: Record<ItemStatus, number>;
}
export interface Issue { kind: string; item_id: number; item: string; annotation_id: number | null; [k: string]: unknown }
export interface Checks { totals: Record<string, number>; issues: Issue[]; truncated: boolean }
export type ItemOrder = "id" | "errors" | "pending";

const BASE = "/api/annotate";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, init);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}
const send = <T>(method: string, path: string, body: unknown) =>
  req<T>(path, { method, headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

export const ann = {
  projects: () => req<Project[]>("/projects"),
  project: (id: number) => req<Project>(`/projects/${id}`),
  createProject: (body: { name: string; labels: (Partial<Label> | string)[]; tags: (Partial<TagDef> | string)[]; dataset?: string }) =>
    send<Project>("POST", "/projects", body),
  patchProject: (id: number, body: { name?: string; labels?: Partial<Label>[]; tags?: Partial<TagDef>[] }) => send<Project>("PATCH", `/projects/${id}`, body),
  deleteProject: (id: number) => req<void>(`/projects/${id}`, { method: "DELETE" }),
  createDataset: (projectId: number, name: string) => send<DatasetRow>("POST", `/projects/${projectId}/datasets`, { name }),
  dataset: (id: number) => req<DatasetInfo>(`/datasets/${id}`),
  deleteDataset: (id: number) => req<void>(`/datasets/${id}`, { method: "DELETE" }),
  items: (id: number, opts: { status?: string; after?: number | null; limit?: number; order?: ItemOrder; q?: string } = {}) => {
    const p = new URLSearchParams();
    if (opts.status) p.set("status", opts.status);
    if (opts.after != null) p.set("after", String(opts.after));
    if (opts.limit) p.set("limit", String(opts.limit));
    if (opts.order && opts.order !== "id") p.set("order", opts.order);
    if (opts.q) p.set("q", opts.q);
    return req<{ items: Item[]; next: number | null }>(`/datasets/${id}/items?${p}`);
  },
  importFolder: (id: number, path: string) => send<{ added: number }>("POST", `/datasets/${id}/folder`, { path, recursive: true }),
  upload: (id: number, files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    return req<{ added: number; skipped: number }>(`/datasets/${id}/upload`, { method: "POST", body: form });
  },
  importFile: (id: number, file: File, format: string, mode: "replace" | "append", polygons = false) => {
    const form = new FormData();
    if (polygons) form.append("polygons", "true");
    form.append("file", file, file.name);
    form.append("format", format);
    form.append("mode", mode);
    return req<{ items: number; annotations: number; unmatched: string[]; unmatched_count: number }>(`/datasets/${id}/import`, { method: "POST", body: form });
  },
  exportUrl: (id: number, format: string, all: boolean, frameStep = 1) => `${BASE}/datasets/${id}/export?format=${format}&all=${all}${frameStep > 1 ? `&frame_step=${frameStep}` : ""}`,
  stats: (id: number) => req<Stats>(`/datasets/${id}/stats`),
  checks: (id: number) => req<Checks>(`/datasets/${id}/checks`),
  pending: (id: number, accept: boolean, min_confidence = 0, label_ids?: number[]) =>
    send<{ changed: number }>("POST", `/datasets/${id}/pending`, { accept, min_confidence, label_ids }),
  snapshot: (id: number, body: { name?: string; val_fraction: number; seed?: number; frame_step?: number }) => send<Snapshot>("POST", `/datasets/${id}/snapshots`, body),
  train: (snapshotId: number, body: { recipe: string; name?: string; overrides: string[]; weights?: string; gpus?: number | null }) =>
    send<Job & { warnings?: string[] }>("POST", `/snapshots/${snapshotId}/train`, body),
  prelabel: (id: number, body: { recipe?: string; weights?: string; job_id?: number; conf: number; mode: string; video_step?: number }) =>
    send<Job>("POST", `/datasets/${id}/prelabel`, body),
  item: (id: number, status?: string) =>
    req<{ item: Item; annotations: Ann[]; prev: number | null; next: number | null }>(`/items/${id}${status ? `?status=${status}` : ""}`),
  save: (id: number, annotations: Ann[], status?: ItemStatus) =>
    send<{ item: Item; annotations: Ann[] }>("PUT", `/items/${id}/annotations`, { annotations, status }),
  setStatus: (ids: number[], status: ItemStatus) => send<{ changed: number }>("POST", "/items/status", { ids, status }),
  deleteItems: (ids: number[]) => send<{ deleted: number }>("POST", "/items/delete", { ids }),
  imageUrl: (id: number, thumb?: 128 | 256 | 512) => `${BASE}/items/${id}/image${thumb ? `?thumb=${thumb}` : ""}`,
  frameUrl: (id: number, frame: number) => `${BASE}/items/${id}/frame/${frame}`,
};

export const STATUS_TONE: Record<ItemStatus, "muted" | "blue" | "accent" | "gold"> = {
  unlabeled: "muted", in_progress: "blue", done: "accent", reviewed: "gold",
};

/** "car, person\nbike" -> ["car", "person", "bike"] (unique, trimmed). */
export function parseNames(text: string): string[] {
  return [...new Set(text.split(/[,\n]/).map((s) => s.trim()).filter(Boolean))];
}
