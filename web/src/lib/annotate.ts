// Client for the annotation API (cvlib/server/annotate_api.py).
import { careful } from "./conflict";
import { annotatorHeader } from "./people";
import { trackingLink, type ActionOverview, type LabelSegment, type PoseSource } from "./actions";
import type { Job } from "./api";
import { ApiError, apiUrl, ask, json, request } from "./http";
import type { Skeleton } from "./keypoints";
import { deflate, inflate, type MaskLayer } from "./semseg";

export type ItemStatus = "unlabeled" | "in_progress" | "done" | "reviewed";
export const ITEM_STATUSES: ItemStatus[] = ["unlabeled", "in_progress", "done", "reviewed"];
export type AttrType = "bool" | "select" | "text";

export interface AttrDef { name: string; type: AttrType; options?: string[] }
export interface Label { id: number; name: string; color: string; attributes: AttrDef[]; skeleton?: Skeleton; isthing?: boolean }
export interface TagDef { id: number; name: string; color?: string }
export type ProjectTask = "detect" | "classify" | "semantic_seg" | "keypoint" | "action" | "rotated" | "ocr" | "anomaly" | "panoptic" | "vos" | "video";
/** What these projects label pixel by pixel or per image is counted by the server in one form. */
export interface Readiness {
  unit: "texts" | "images" | "videos"; used: number; total: number; frames?: number; characters?: string; warnings?: string[];
  rows: { key: string; count: number; example: number | null }[];
  classes: { name: string; count: number; color?: string }[];
}
export interface MaskFrames { frames: { frame: number; state: "confirmed" | "propagated"; objects: number[] }[]; objects: number[] }
export type AssistShape = "bbox" | "polygon" | "rotated_box";
export type MaskLayerName = "label" | "pending";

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
export interface SnapshotSplit { images?: number; sources?: number; recordings?: number; segments?: number; boxes?: number; texts?: number; videos?: number; frames?: number; per_class?: Record<string, number> }
export type SplitPart = "train" | "val" | "test";
/** What stays in one part of a split: a folder, or names that differ only in the number at the end. */
export type GroupBy = "" | "folder" | "name";
export interface SplitInfo { train: number; val: number; test: number; auto: number; groups: number; largest: { name: string; items: number }[] }
export interface Snapshot {
  id: number; dataset_id: number; name: string; path: string; val_fraction: number; seed: number;
  counts: { train?: SnapshotSplit; val?: SnapshotSplit; test?: SnapshotSplit; split?: { fixed: number; kept: number }; datasets?: number[]; task?: string; skipped?: Record<string, number>; missing_classes?: { train: string[]; val: string[] } };
  created_at: number;
}
/** Readiness of a classification dataset (cvlib.annotate.classes.Classes.readiness). */
export interface ClassificationStats {
  counts: { total: number; labeled: number; segments?: number; unlabeled: number; pending: number; multiple: number; not_done: number; videos: number };
  examples: Record<"unlabeled" | "pending" | "multiple" | "not_done" | "videos", number[]>;
  per_class: { label_id: number; name: string; count: number }[];
  empty_classes: string[];
}
export type SegReadinessKey = "all_ignore" | "partial" | "unlabeled" | "pending" | "invalid" | "videos";
/** Readiness of a semantic segmentation dataset (cvlib.annotate.semseg.ClassMasks.readiness). */
export interface SegmentationStats {
  counts: { total: number; valid: number; not_done: number } & Record<SegReadinessKey, number>;
  examples: Partial<Record<SegReadinessKey | "not_done", number[]>>;
  per_class: { label_id: number; name: string; color?: string; pixels: number }[];
  labelled_pixels: number; pixels: number; invalid_pixels: number; invalid_values: number[];
  empty_classes: string[];
}
export interface DatasetInfo extends DatasetRow {
  project: Project;
  status_counts: Record<ItemStatus, number>;
  items: number;
  pending: number;
  pending_done?: number; // finished items with predictions that nobody accepted or rejected
  videos?: number;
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
  doubt?: number | null; // how unsure the model is of the predictions waiting for review, 0 to 1
  fp: number;
  fn: number;
  updated_at: number;
  split?: SplitPart | ""; // fixed for this part; else snapshots decide
  group?: string;
  assignee?: string;
  labeled_by?: string;
  reviewed_by?: string;
  tags?: { accepted: number[]; pending: number[]; segments?: number }; // image-level tags (a classification image's class)
}
export interface Ann {
  id?: number;
  shape_type: "bbox" | "polygon" | "tag" | "keypoints" | "rotated_box" | "mask";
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
  classification?: ClassificationStats;
  segmentation?: SegmentationStats;
  keypoints?: KeypointStats;
  readiness?: Readiness;
}
export type KptIssueKey = "no_box" | "no_keypoints" | "pending_only" | "wrong_length" | "other_label";
/** Readiness of a keypoint dataset (see cvlib.annotate.keypoints.Keypoints.readiness). */
export interface KeypointStats {
  skeleton: Skeleton;
  items: { total: number; done: number; not_done: number; videos: number; frames: number; with_instances: number };
  instances: { total: number; usable: number; pending_points: number; rejected_points: number } & Record<KptIssueKey, number>;
  per_keypoint: { index: number; name: string; visible: number; occluded: number; unlabelled: number; pending: number }[];
  examples: Partial<Record<KptIssueKey | "videos" | "not_done", number[]>>;
  handling: Record<string, string>;
  empty_keypoints: string[];
}
/** The labelled frames and tracks of a video in a keypoint project (PoseVideoStore.keypoint_frames). */
export interface KeypointFrames {
  frames: { frame: number; instances: number; usable: number; pending: number }[];
  tracks: { track_id: number; first: number; last: number; instances: number; pending: number }[];
}
export interface PoseImport { videos: { item_id: number; name: string; frames: number }[]; skipped: { sequence: string; reason: string }[] }
export interface Issue { kind: string; item_id: number; item: string; annotation_id: number | null; [k: string]: unknown }
export interface Checks { totals: Record<string, number>; issues: Issue[]; truncated: boolean }
/** What one person has to do and did in a dataset; the name "" counts the items assigned to nobody. */
export interface Person { name: string; assigned: number; finished: number; labeled: number; reviewed: number }
/** Two datasets with the same files compared (cvlib.annotate.agreement). */
export interface Agreement {
  task: string;
  first: { id: number; name: string };
  second: { id: number; name: string };
  items: number;
  waiting: number;
  unshared: number;
  classes: { same: number; kappa: number | null } | null;
  shapes: { first: number; second: number; paired: number; f1: number; iou: number; overlap: number | null; texts: number | null; points: number | null } | null;
  pixels: { same: number; kappa: number | null; miou: number } | null;
  pairs: { first: string; second: string; count: number }[];
  files: { first: number; second: number; name: string; score: number; by: string[]; settled: boolean; differs: boolean; job?: number }[]; // job: action projects, whose files are videos of a pose job
}
/** Where the labels of one side of a compared file are opened. */
export const openCompared = (rep: Agreement, f: Agreement["files"][number], side: "first" | "second") =>
  f.job != null ? trackingLink(f.job, { sequence: f.name, dataset: rep[side].id }) : `/annotate/${f[side]}`;
type Side = { item: Item; annotations: (Ann & { id: number })[] };
/** What two people answered for one file; ``rows``: which shapes are the same object (``null``: only the other has it). */
export interface Differences {
  task: string; whole: boolean; settled: boolean; version: string; first: Side; second: Side;
  rows: { first: number | null; second: number | null; iou: number; differs: boolean }[];
}
/** What a shape has in both kinds of differences. */
export type Drawn = Pick<Ann, "shape_type" | "geometry" | "label_id" | "attributes" | "track_id" | "frame">;
type ActionSide = { item: { id: number; name: string }; annotations: (Drawn & { id: number })[] };
/** The same for a video of an action project: segments, without a picture to draw them on. */
export type ActionDifferences = Omit<Differences, "version" | "first" | "second"> & { first: ActionSide; second: ActionSide };
export type Take = "first" | "second" | { first: number[]; second: number[] };
export type ItemOrder = "id" | "errors" | "pending" | "unsure";
/** The items the annotation page walks through, as in its address: ``status=unlabeled&order=unsure``. */
export const queueOf = (from: URLSearchParams | { status?: string; order?: string; who?: string }): string | undefined => {
  const get = (k: string) => (from instanceof URLSearchParams ? from.get(k) : (from as Record<string, string | undefined>)[k]);
  return new URLSearchParams(QUEUE.flatMap((k) => { const v = get(k); return v && v !== "id" ? [[k, v]] : []; })).toString() || undefined;
};
export const queueParts = (queue?: string): { status?: string; order?: ItemOrder; who?: string } => Object.fromEntries(new URLSearchParams(queue));
const QUEUE = ["status", "order", "who"];

const BASE = "/annotate";
const url = (path: string) => apiUrl(BASE + path);
/** Every request says who is working. */
const signed = (init?: RequestInit): RequestInit => ({ ...init, headers: { ...init?.headers, ...annotatorHeader() } });
const req = <T>(path: string, init?: RequestInit) => request<T>(BASE + path, signed(init));
const send = <T>(method: string, path: string, body: unknown, headers: Record<string, string> = {}) =>
  req<T>(path, json(method, body, headers));
/** A mask as the body of a save. */
const bytes = async (data: Uint8Array) => ({ type: { "content-type": "application/octet-stream" }, body: (await deflate(data)) as BodyInit });
type Versioned = { version?: string };

type SegmentBody = Pick<LabelSegment, "track_id" | "start_frame" | "end_frame" | "label_id">;

export const ann = {
  projects: () => req<Project[]>("/projects"),
  practice: () => req<DatasetInfo>("/practice", { method: "POST" }),
  project: (id: number) => req<Project>(`/projects/${id}`),
  createProject: (body: { name: string; labels: (Partial<Label> | string)[]; tags: (Partial<TagDef> | string)[]; task?: ProjectTask; dataset?: string; skeleton?: Skeleton | string }) =>
    send<Project>("POST", "/projects", body),
  patchProject: (id: number, body: { name?: string; labels?: Partial<Label>[]; tags?: Partial<TagDef>[] }) => send<Project>("PATCH", `/projects/${id}`, body),
  deleteProject: (id: number) => req<void>(`/projects/${id}`, { method: "DELETE" }),
  createDataset: (projectId: number, name: string) => send<DatasetRow>("POST", `/projects/${projectId}/datasets`, { name }),
  dataset: (id: number) => req<DatasetInfo>(`/datasets/${id}`),
  deleteDataset: (id: number) => req<void>(`/datasets/${id}`, { method: "DELETE" }),
  items: (id: number, opts: { status?: string; after?: number | null; limit?: number; order?: ItemOrder; q?: string; who?: string } = {}) => {
    const p = new URLSearchParams();
    if (opts.status) p.set("status", opts.status);
    if (opts.after != null) p.set("after", String(opts.after));
    if (opts.limit) p.set("limit", String(opts.limit));
    if (opts.order && opts.order !== "id") p.set("order", opts.order);
    if (opts.q) p.set("q", opts.q);
    if (opts.who) p.set("who", opts.who);
    return req<{ items: Item[]; next: number | null }>(`/datasets/${id}/items?${p}`);
  },
  importFolder: (id: number, path: string, classes = false) => send<{ added: number; classed?: number }>("POST", `/datasets/${id}/folder`, { path, recursive: true, classes }),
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
    return req<{ items: number; annotations: number; added?: number; unmatched: string[]; unmatched_count: number }>(`/datasets/${id}/import`, { method: "POST", body: form });
  },
  exportUrl: (id: number, format: string, all: boolean, frameStep = 1, pending = false) =>
    url(`/datasets/${id}/export?format=${format}&all=${all}${frameStep > 1 ? `&frame_step=${frameStep}` : ""}${pending ? "&pending=true" : ""}`),
  /** ``also``: counted together with these datasets of the project, a file they share once. */
  stats: (id: number, also: number[] = []) => req<Stats>(`/datasets/${id}/stats${also.length ? `?${also.map((x) => `also=${x}`).join("&")}` : ""}`),
  checks: (id: number) => req<Checks>(`/datasets/${id}/checks`),
  split: (id: number, groupBy: GroupBy = "") => req<SplitInfo>(`/datasets/${id}/split?group_by=${groupBy}`),
  setSplit: (id: number, body: { split?: SplitPart | ""; group?: string; q?: string }) => send<{ changed: number }>("POST", `/datasets/${id}/split`, body),
  /** The newest jobs that pre-label the dataset or train on a snapshot of it. */
  jobs: (id: number) => req<Job[]>(`/datasets/${id}/jobs`),
  people: (id: number) => req<Person[]>(`/datasets/${id}/people`),
  assign: (id: number, body: { names: string[]; q?: string; status?: string; only_free?: boolean }) => send<{ assigned: Record<string, number> }>("POST", `/datasets/${id}/assign`, body),
  second: (id: number, body: { share: number; assignee: string }) => send<DatasetInfo>("POST", `/datasets/${id}/second`, body),
  differences: (id: number, other: number) => req<Differences>(`/items/${id}/differences?other=${other}`),
  actionDifferences: (source: number, other: number) => req<ActionDifferences>(`/actions/sources/${source}/differences?other=${other}`),
  /** ``action``: the ids are those of videos in action projects. */
  settle: (id: number, other: number, take: Take, action = false): Promise<unknown> => action ? send("POST", `/actions/sources/${id}/settle`, { other, take }) : careful(id, undefined, (h) => send<{ item: Item; version: string }>("POST", `/items/${id}/settle`, { other, take }, h)),
  unsettle: (id: number, action = false) => send<unknown>("DELETE", `${action ? "/actions/sources" : "/items"}/${id}/settle`, undefined),
  agreement: (id: number, other: number) => req<Agreement>(`/datasets/${id}/agreement?other=${other}`),
  pending: (id: number, accept: boolean, min_confidence = 0, label_ids?: number[], item_ids?: number[]) =>
    send<{ changed: number }>("POST", `/datasets/${id}/pending`, { accept, min_confidence, label_ids, item_ids }),
  snapshot: (id: number, body: { name?: string; val_fraction: number; seed?: number; frame_step?: number; include_partial?: boolean; test_fraction?: number; group_by?: GroupBy; also?: number[] }) => send<Snapshot>("POST", `/datasets/${id}/snapshots`, body),
  train: (snapshotId: number, body: { recipe: string; name?: string; overrides: string[]; weights?: string; gpus?: number | null }) =>
    send<Job & { warnings?: string[] }>("POST", `/snapshots/${snapshotId}/train`, body),
  prelabel: (id: number, body: { recipe?: string; weights?: string; job_id?: number; conf?: number; mode?: string; stretch?: number; video_step?: number; item_id?: number; frame?: number; direction?: string }) =>
    send<Job>("POST", `/datasets/${id}/prelabel`, body),
  /** ``frame``: only the annotations of that video frame (an image's are all on frame 0). */
  item: (id: number, queue?: string, frame?: number) => {
    const q = new URLSearchParams({ ...queueParts(queue), ...(frame != null ? { frame: String(frame) } : {}) }).toString();
    return req<{ item: Item; annotations: Ann[]; version?: string; prev: number | null; next: number | null }>(`/items/${id}${q ? `?${q}` : ""}`);
  },
  save: (id: number, annotations: Ann[], status?: ItemStatus, frame?: number) =>
    careful(id, frame, (h) => send<{ item: Item; annotations: Ann[] } & Versioned>("PUT", `/items/${id}/annotations${frame != null ? `?frame=${frame}` : ""}`, { annotations, status }, h)),
  keypointFrames: (id: number) => req<KeypointFrames>(`/items/${id}/keypoint-frames`),
  /** Give a track another ID on a frame range; the track that has that ID there gets the old one. */
  changeTrack: (id: number, body: { track_id: number; to: number; start?: number; end?: number }) => send<{ changed: number }>("POST", `/items/${id}/tracks`, body),
  importPoses: (dataset: number, body: { job_id: number; node?: string; sequences?: string[]; conf?: number }) => send<PoseImport>("POST", `/datasets/${dataset}/poses`, body),
  setStatus: (ids: number[], status: ItemStatus) => send<{ changed: number }>("POST", "/items/status", { ids, status }),
  deleteItems: (ids: number[]) => send<{ deleted: number }>("POST", "/items/delete", { ids }),
  // action datasets: time segments of the tracks of pose jobs
  actions: (id: number) => req<ActionOverview>(`/datasets/${id}/actions`),
  segments: (id: number, job: number, sequence: string, node?: string) =>
    req<{ source: PoseSource | null; segments: LabelSegment[] }>(`/datasets/${id}/actions/segments?${new URLSearchParams({ job_id: String(job), sequence, ...(node ? { node } : {}) })}`),
  addSegment: (id: number, body: SegmentBody & { job_id: number; node?: string; sequence: string }) => send<LabelSegment>("POST", `/datasets/${id}/actions/segments`, body),
  changeSegment: (segment: number, body: SegmentBody) => send<LabelSegment>("PUT", `/actions/segments/${segment}`, body),
  deleteSegment: (segment: number) => req<void>(`/actions/segments/${segment}`, { method: "DELETE" }),
  /** Take videos of a pose job into the dataset without labels. */
  addSources: (id: number, body: { job_id: number; node: string; sequences?: string[] }) => send<PoseSource[]>("POST", `/datasets/${id}/actions/sources`, body),
  patchSource: (source: number, body: { group?: string; accept?: boolean; finished?: boolean }) => send<PoseSource>("PATCH", `/actions/sources/${source}`, body),
  deleteSource: (source: number) => req<void>(`/actions/sources/${source}`, { method: "DELETE" }),
  /** A class mask (semantic segmentation): zeros when the image has none yet. */
  mask: async (id: number, layer: MaskLayerName = "label"): Promise<MaskLayer> => {
    const res = await ask(`${BASE}/items/${id}/mask?layer=${layer}`, signed());
    const width = Number(res.headers.get("x-width")), height = Number(res.headers.get("x-height"));
    const data = await inflate(new Uint8Array(await res.arrayBuffer()));
    if (data.length !== width * height) throw new ApiError(500, `mask of ${data.length} pixels for a ${width}x${height} image`);
    return { width, height, data, exists: res.headers.get("x-exists") === "1" };
  },
  saveMask: async (id: number, data: Uint8Array, layer: MaskLayerName = "label", status?: ItemStatus) => {
    const q = new URLSearchParams({ layer, ...(status ? { status } : {}) });
    const { type, body } = await bytes(data);
    return careful(id, undefined, (h) => req<Item & Versioned>(`/items/${id}/mask?${q}`, { method: "PUT", headers: { ...type, ...h }, body }));
  },
  /** Both layers and the classes of the segments of a panoptic image. */
  saveSegments: async (id: number, label: Uint8Array, pending: Uint8Array, table: Record<number, number>, status?: ItemStatus) => {
    const both = new Uint8Array(label.length + pending.length);
    both.set(label); both.set(pending, label.length);
    const q = new URLSearchParams({ segments: JSON.stringify(table), ...(status ? { status } : {}) });
    const { type, body } = await bytes(both);
    return careful(id, undefined, (h) => req<Item & Versioned>(`/items/${id}/segments?${q}`, { method: "PUT", headers: { ...type, ...h }, body }));
  },
  // masks of objects in videos
  maskFrames: (id: number) => req<MaskFrames>(`/items/${id}/mask-frames`),
  resolveFrames: (id: number, body: { accept: boolean; start?: number; end?: number }) => send<{ changed: number }>("POST", `/items/${id}/mask-frames`, body),
  frameMask: async (id: number, frame: number): Promise<{ data: Uint8Array; state: "confirmed" | "propagated" | ""; version?: string }> => {
    const res = await ask(`${BASE}/items/${id}/frame/${frame}/mask`, signed());
    return { data: await inflate(new Uint8Array(await res.arrayBuffer())), state: (res.headers.get("x-state") ?? "") as "confirmed" | "propagated" | "", version: res.headers.get("x-version") ?? "" };
  },
  saveFrameMask: async (id: number, frame: number, data: Uint8Array) => {
    const { type, body } = await bytes(data);
    return careful(id, frame, (h) => req<Item & Versioned>(`/items/${id}/frame/${frame}/mask`, { method: "PUT", headers: { ...type, ...h }, body }));
  },
  deleteFrameMask: (id: number, frame: number) => req<Item>(`/items/${id}/frame/${frame}/mask`, { method: "DELETE" }),
  /** The same as an editable shape; null when nothing is found. */
  assistShape: async (id: number, points: [number, number, number][], box: number[] | null, shape: AssistShape, frame = 0): Promise<number[] | null> =>
    (await send<{ geometry: number[] | null }>("POST", `/items/${id}/assist`, { points, box, shape, frame })).geometry,
  /** The object at the clicks ``[x, y, 1 | 0]`` and / or box ``xyxy`` (Segment Anything): a 0/1 mask, nothing is stored. */
  assist: async (id: number, points: [number, number, number][], box: number[] | null, frame = 0): Promise<Uint8Array> => {
    const res = await ask(`${BASE}/items/${id}/assist`, signed(json("POST", { points, box, frame })));
    return inflate(new Uint8Array(await res.arrayBuffer()));
  },
  maskPngUrl: (id: number, layer: MaskLayerName = "label", color = false) => url(`/items/${id}/mask.png?layer=${layer}${color ? "&color=true" : ""}`),
  imageUrl: (id: number, thumb?: 128 | 256 | 512) => url(`/items/${id}/image${thumb ? `?thumb=${thumb}` : ""}`),
  /** The mask its annotator had made, also after the item was settled. */
  answerMaskUrl: (id: number, frame?: number) => url(`/items/${id}/mask.png?color=true&original=true${frame == null ? "" : `&frame=${frame}`}`),
  frameUrl: (id: number, frame: number) => url(`/items/${id}/frame/${frame}`),
  skeletonTemplates: () => req<{ templates: Record<string, Skeleton>; coordinates: string; visibility: Record<string, string> }>("/skeleton-templates"),
};

export const STATUS_TONE: Record<ItemStatus, "muted" | "blue" | "accent" | "gold"> = {
  unlabeled: "muted", in_progress: "blue", done: "accent", reviewed: "gold",
};

/** "car, person\nbike" -> ["car", "person", "bike"] (unique, trimmed). */
export function parseNames(text: string): string[] {
  return [...new Set(text.split(/[,\n]/).map((s) => s.trim()).filter(Boolean))];
}

/** The single class an image has (classification projects): accepted class, pending prediction, conflict.
 * Labelled stretches of a video (lib/cuts) are not meant. With ``classes``, tags of a class removed from the project are left out, as the server does. */
export function imageClass(anns: Ann[], classes?: { id: number }[]): { accepted: Ann[]; pending: Ann[] } {
  const known = classes ? new Set(classes.map((c) => c.id)) : null;
  const tags = anns.filter((a) => a.shape_type === "tag" && a.geometry.length !== 2 && (!known || known.has(a.label_id)));
  return { accepted: tags.filter((a) => a.status === "accepted"), pending: tags.filter((a) => a.status === "pending") };
}

/** Whether the image can be marked done: exactly one (known) accepted class. */
export function classReady(anns: Ann[], classes?: { id: number }[]): boolean {
  return imageClass(anns, classes).accepted.length === 1;
}

/** Annotations after choosing class ``labelId`` for the whole image: one accepted manual class, nothing pending. */
export function chooseClass(anns: Ann[], labelId: number): Ann[] {
  const keep = anns.filter((a) => a.shape_type !== "tag");
  const prev = anns.find((a) => a.shape_type === "tag" && a.label_id === labelId);
  const fromModel = prev && prev.status === "pending";
  return [...keep, {
    shape_type: "tag", geometry: [], label_id: labelId, attributes: {}, flag: "",
    // accepting the model's suggestion keeps where it came from; any other choice is a person's
    source: fromModel ? prev.source : "manual", status: "accepted", confidence: fromModel ? prev.confidence : null,
  }];
}

/** Annotations after rejecting the pending class prediction(s). */
export function rejectPendingClass(anns: Ann[]): Ann[] {
  return anns.filter((a) => !(a.shape_type === "tag" && a.status === "pending"));
}

/** Projects with one class per file, which are the tags: whole images, or whole videos. */
export const oneClass = (task: string | undefined): boolean => task === "classify" || task === "video";
/** For ``t(key, about(task))``: the text about videos (``key_video``) where there is one. */
export const about = (task: string | undefined): { context?: string } => (task === "video" ? { context: "video" } : {});
