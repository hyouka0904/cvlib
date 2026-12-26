// Typed client for the cvlib server API (cvlib/server/app.py).
import type { ActionResults, ActionRun, PoseJob } from "./actions";
import type { NodeCatalog, PIssue, PSpec } from "./pipeline";
import type { Skeleton } from "./keypoints";

export type JobStatus = "queued" | "running" | "pausing" | "cancelling" | "paused" | "done" | "failed" | "cancelled";
export type JobKind = "train" | "eval" | "bench" | "predict" | "export" | "prelabel" | "pipeline" | "track_eval" | "external" | "analyze" | "cameras";
export const ACTIVE: JobStatus[] = ["running", "pausing", "cancelling"];
export const UNFINISHED: JobStatus[] = ["queued", "running", "pausing", "cancelling", "paused"];

export interface Job {
  id: number;
  name: string;
  kind: JobKind;
  status: JobStatus;
  priority: number;
  gpus: number;
  recipe: string;
  recipe_id: string | null;
  overrides: string[];
  extra_args: string[];
  work_dir: string;
  sweep_id: number | null;
  variant?: string | null; // its row in the table of a study
  seed?: number | null;
  stop_reason?: string; // why the scheduler ended it early
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  pid: number | null;
  gpu_ids: number[];
  exit_code: number | null;
  error: string;
  resume: boolean;
  restarts: number;
  latest?: { epoch?: number; progress?: number };
  command?: string[];
  has_test?: boolean; // of a training job (single-job view): its snapshot has a test part
  checkpoint?: string | null; // of a training job (single-job view)
  task?: string | null; // model task of the job's recipe (single-job view); null when unknown
  artifacts?: string[]; // report files the job has written (single-job view): result.json, errors.json, classification.json, segmentation.json
}

export interface Recipe {
  id: string;
  name: string;
  model?: string;
  scale?: string | null;
  num_classes?: number | null;
  img_size?: number | number[] | null;
  train_set?: string | null;
  val_set?: string | null;
  epochs?: number | null;
  weights?: string | null; // the published weights of this very model
  pretrained?: { source?: string; path?: string } | null; // weights that the recipe itself starts from
  schedule?: string | null;
  augment?: string | null;
  optimizer?: string | null;
  lr?: number | null;
  batch?: number | null;
  criterion?: string | null;
  experiment?: string | null; // an own experiment instead of a model graph
  own?: string[]; // code of the user's that takes part
  losses?: unknown;
  metrics?: unknown;
  task?: string | null; // the model graph's task: "detect" | "instance_seg" | "classify" | "semantic_seg"
  error?: string;
}

export interface Shape { channels: number; stride: number | string; kind: string }
export interface GraphNode {
  id: string;
  type: string;
  group: string | null;
  category: string | null;
  inputs: string[];
  args: Record<string, unknown>;
  resolved_args?: Record<string, unknown>;
  in_shapes?: Shape[];
  out_shapes?: Shape[];
  params?: number;
}
export interface Issue { node: string | null; message: string }
export interface GraphInfo {
  name?: string;
  scale?: { depth: number; width: number };
  scales?: Record<string, { depth: number; width: number }>;
  inputs?: { id: string; channels: number }[];
  outputs?: string[];
  nodes: GraphNode[];
  valid: boolean;
  issues: Issue[];
  total_params?: number;
  layout?: Record<string, [number, number]>;
}
export interface GraphSummary { id: string; name: string; task?: string; scales?: string[]; nodes?: number; groups?: Record<string, number>; error?: string }

export interface Component {
  name: string;
  category: string;
  ports_in: number | "*";
  ports_out: number | null; // null: an own module, known once it is connected
  uses_targets: boolean;
  doc: string;
  args_schema: { properties?: Record<string, SchemaProp>; required?: string[] };
  scaled: Record<string, "width" | "depth">;
}
export interface OwnComponent extends Component { source: string; line: number; auto: string | null; unusable: string }
export interface OwnSource {
  name: string; path: string; stamp: string; components: OwnComponent[];
  problems: OwnProblem[];
  functions?: OwnFunction[]; experiments?: OwnExperiment[];
}
export interface OwnProblem { message: string; file: string; line: number | null; component: string }
export interface OwnFunction { name: string; line: number; args: string[]; doc: string; collects: boolean; likely: boolean }
export interface OwnExperiment { name: string; line: number; args: Record<string, unknown>; doc: string; metrics: Record<string, "higher" | "lower">; scene?: boolean }
export interface Trial {
  ok: boolean; steps: { name: string; ok: boolean; detail: string; seconds: number }[]; problems: OwnProblem[]; notes: string[];
  losses: Record<string, number | null>; metrics: Record<string, number | null>;
}
export interface InputPreview { batch: string; notes: string[]; tiles: { image: string | null; text: string }[] }
export type FileKind = "folder" | "image" | "video" | "media" | "python" | "weights" | "onnx" | "results" | "data" | "shape" | "any";
export interface FolderList { path: string; parent: string | null; separator: string; folders: string[]; files: string[]; more: boolean; places: { name: string; path: string }[] }
export interface SchemaProp { type?: string; default?: unknown; anyOf?: SchemaProp[]; enum?: unknown[]; items?: SchemaProp; title?: string; description?: string }

/** The description of an external model (docs/features/external-models.md). */
export interface ExternalBody { spec: Record<string, unknown>; limit?: number | null; gpus?: number | null }
export interface ExternalData { label: string; task: string; data: Record<string, string>; source: "snapshot" | "recipe" }
export interface ExternalCheck { task: string; images: number; classes: string[]; dataset: string; metric: string; empty: number }
export interface ExternalRow {
  name: string; task: string; metric: string; metrics: Record<string, number>; dataset: string; images: number; trial: boolean | null;
  size?: { params?: number; input?: number | number[]; file_mb?: number } | null;
  speed?: { latency_ms?: number } | null;
  external: { from: "onnx" | "predictions"; info?: { source?: string; params?: number; gflops?: number; input?: string | number; latency_ms?: number } };
  _job?: number | null; _file?: string | null;
}

export interface LeaderRow {
  name: string;
  family: string;
  recipe: string;
  recipe_id: string;
  weights: string;
  task: string;
  metric: string;
  metric_label: string;
  set: string | null;
  images: number | null;
  published: number;
  note: string | null;
  input: number | string;
  source: string;
  params: number | null;
  gflops: number | null;
  speed: { latency_ms?: number; fps?: number; device?: string } | null;
  measured: number | null;
  trial: { value: number; images: number | null; job: number | null } | null;
  verified: boolean;
}

export interface Gpu { index: number; name: string; util: number | null; memory_used: number | null; memory_total: number | null; temperature: number | null }
export interface SystemInfo {
  version: string;
  python: string;
  torch: string;
  platform: string;
  cpu_count: number;
  cvlib_home: string;
  cuda: string | null;
  gpus: Gpu[];
  disk: { total: number; free: number } | null;
  scheduler: { running: boolean; gpus: number[]; reserved: number[]; max_cpu_jobs: number };
}

export interface MetricPoint { step: number; phase: string; name: string; value: number; time?: number }
/** ``polygon``: instance segmentation only, the mask outline as flat [x1, y1, ...] in image pixels (null: empty mask). */
export interface Detection { box: [number, number, number, number]; score: number; label: number; name: string; polygon?: number[] | null }
export interface ClassResult { label: number; name: string; score: number; class_id?: number; top: { label: number; name: string; score: number }[] }
export interface TaskInfo { name: string; label: string; metric: string; better: "higher" | "lower"; kit: boolean; inputs: "image" | "pair" | "video" | "video_mask" | "poses"; frames: boolean }
export interface LiveStream {
  id: string; source: string; kind: "camera" | "url" | "file"; state: "starting" | "running" | "ended" | "failed" | "stopped"; error: string | null;
  created: number; frames: number; skipped: number; source_fps: number; width: number | null; height: number | null; recipe: string; weights: string | null; conf: number;
  fps?: number; latency_ms?: { mean: number; p95: number }; model_ms?: number;
}
export interface NewStream { source: string; recipe: string; weights?: string; conf: number; overrides?: string[]; loop?: boolean }
export interface ReportTable { title: string; columns: string[]; rows: (string | number | null)[][] }
export interface TaskReport {
  task: string; best_metric: string; metrics: Record<string, number>;
  metric_info: Record<string, { better: "higher" | "lower"; percent: boolean }>;
  tables: ReportTable[]; samples: { name: string; score: number | null; note: string; image?: string }[];
  num_samples: number; epoch?: number; best_epoch?: number | null; protocol?: string; warnings?: string[];
  files?: { name: string; file?: string; bytes?: number }[];
}
export interface PredictResult {
  output?: { data: Record<string, unknown>; tables: ReportTable[]; image_jpg: string | null }; // tasks of cvlib.kits
  width: number; height: number; detections: Detection[]; time_ms: number; device: string; weights: string;
  class_names: string[] | null; task?: string;
  classification?: ClassResult; // image classifiers: the whole image's class instead of detections
  segmentation?: SegResult; // semantic segmenters: pixel share per class and the colour mask
  keypoints?: KptInstance[]; // keypoint models: one per instance box, points in original image pixels
  skeleton?: Skeleton;
  whole_image_box?: boolean; // no boxes were given: the whole image was one instance
}
export interface KptPoint { name: string; x: number; y: number; score: number }
export interface KptInstance { index: number; box: [number, number, number, number]; keypoints: KptPoint[]; score: number }

export class ApiError extends Error {
  /** ``by``: who changed what a save was refused for (409). */
  constructor(public status: number, message: string, public by = "") {
    super(message);
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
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
  if (res.status === 204) return undefined as T; // the server calls the empty answer JSON
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("json") ? res.json() : res.text()) as Promise<T>;
}

export const post = <T>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

export interface PipelineFile { name: string; modified: number; path: string; description?: string; nodes?: Record<string, string>; error?: string }
export interface PipelineDoc { name: string; yaml: string; spec: PSpec | null; modified: number; issues: PIssue[] }
export interface PipelineTemplate { name: string; description: string; nodes: Record<string, string> }
export interface Queued { jobs: Job[]; warnings: string[]; sweep?: { id: number; name: string } }

export interface SeqRecord { name: string; path: string; frames: number; fps: number; width: number; height: number; is_video: boolean; start: number; stride: number; end?: number }
export interface TimingGroup { seconds: number; ms_per_frame: number | null; fps: number | null; frames_run?: number; frames_cached?: number; ms_per_model_frame?: number | null }
export type MetricRow = Record<string, number>;
export interface TrackingInfo {
  sequences: SeqRecord[];
  frames: number;
  fps: number | null;
  seconds: number;
  timing: { groups: Record<string, TimingGroup>; nodes: Record<string, { type: string; group: string; seconds: number; ms_per_frame: number | null }> };
  warnings: PIssue[];
  pipeline: PSpec;
  trackers: Record<string, { type: string; files: Record<string, string>; tracks: number; class_names: string[] | null; params: Record<string, unknown> | null }>;
  // image_output: a list; mask_output: class-id PNGs (files), colour overlays, colour masks and classes.json
  outputs: Record<string, { type: string; files?: Record<string, string> | string[]; file?: string; overlays?: string[]; colors?: string[]; classes?: string }>;
  evaluation: ({ node: string; tracks_node: string; all: MetricRow; per_class: Record<string, MetricRow>; per_sequence: Record<string, MetricRow>; sequences: string[] }) | null;
  errors: Record<string, { node: string; file: string; counts: Record<string, number> }>;
  /** JSON outputs holding keypoints of tracks (track-keypoints pipelines), by node id */
  poses?: Record<string, PoseOutput>;
}
export interface PoseSkeleton { name?: string; keypoints: string[]; edges: [number, number][]; flip_pairs?: [number, number][]; sigmas?: number[] | null }
export interface PoseOutput { file: string; meta: string; tracker: string | null; keypoint_node: string; skeleton: PoseSkeleton; min_score: number }
/** A track's keypoints on one frame: [track id, state, [x, y, score, ...] or null, skip reason]. */
export type PoseRow = [number, string, number[] | null, string | null];
export interface PoseFrames { node: string; sequence: string; tracker: string | null; skeleton: PoseSkeleton; min_score: number; smoothed?: boolean; file: string; frames: Record<string, PoseRow[]> }
/** One frame of a tracker's output: rows of [id, x1, y1, x2, y2, score, class, state ("t" tracked / "l" lost), det index]. */
export interface TrackFrame { f: number; t: [number, number, number, number, number, number, number, string, number][] }
export interface TrackError {
  type: "id_switch" | "lost_track" | "fragmentation" | "false_negative" | "false_positive" | "localization";
  frame: number; end: number; frames: number; gt_id: number | null; pred_id: number | null; prev_pred_id?: number; class?: string;
  iou?: number; gap?: number; gt_box?: number[]; pred_box?: number[];
}

export interface NewJob {
  recipe: string;
  kind: JobKind;
  name?: string | null;
  gpus?: number | null;
  priority?: number | null;
  overrides: string[];
  extra_args: string[];
}

const send = <T>(method: string, path: string, body?: unknown) =>
  request<T>(path, { method, headers: { "content-type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

export const pipelines = {
  nodes: () => request<NodeCatalog>("/pipeline/nodes"),
  templates: () => request<PipelineTemplate[]>("/pipeline/templates"),
  fromTemplate: (name: string, fill: Record<string, unknown> = {}) => post<{ spec: PSpec; yaml: string; issues: PIssue[] }>(`/pipeline/templates/${name}`, fill),
  validate: (spec: PSpec, deep = false) => post<{ valid: boolean; issues: PIssue[] }>("/pipeline/validate", { spec, deep }),
  list: () => request<PipelineFile[]>("/pipelines"),
  get: (name: string) => request<PipelineDoc>(`/pipelines/${encodeURIComponent(name)}`),
  exportUrl: (name: string) => `/api/pipelines/${encodeURIComponent(name)}?raw=true`,
  save: (name: string, body: { spec?: PSpec; yaml?: string; overwrite?: boolean; modified?: number | null }) =>
    send<{ name: string; modified: number; spec: PSpec; issues: PIssue[] }>("PUT", `/pipelines/${encodeURIComponent(name)}`, body),
  duplicate: (name: string, to: string) => post<{ name: string }>(`/pipelines/${encodeURIComponent(name)}/duplicate`, { name: to }),
  remove: (name: string) => send<string>("DELETE", `/pipelines/${encodeURIComponent(name)}`),
  run: (body: { name?: string; spec?: PSpec; job_name?: string; overrides?: string[]; priority?: number | null; grid?: Record<string, unknown[]> | null }) =>
    post<Queued>("/pipeline/run", body),
  tracking: (job: number) => request<TrackingInfo>(`/jobs/${job}/tracking`),
  tracks: (job: number, sequence: string, node?: string) =>
    request<{ node: string; frames: TrackFrame[] }>(`/jobs/${job}/tracking/tracks?${new URLSearchParams({ sequence, ...(node ? { node } : {}) })}`),
  gt: (job: number, sequence: string) => request<{ frames: Record<string, [number, number, number, number, number, number, number][]> }>(`/jobs/${job}/tracking/gt?${new URLSearchParams({ sequence })}`),
  errors: (job: number, sequence: string) => request<{ events: TrackError[]; counts: Record<string, number>; loc_thresh: number }>(`/jobs/${job}/tracking/errors?${new URLSearchParams({ sequence })}`),
  poses: (job: number, sequence: string, node?: string, raw = false) =>
    request<PoseFrames>(`/jobs/${job}/tracking/poses?${new URLSearchParams({ sequence, ...(node ? { node } : {}), ...(raw ? { raw: "true" } : {}) })}`),
  poseSeriesUrl: (job: number, sequence: string, track: number, node?: string, format: "csv" | "json" = "csv", raw = false) =>
    `/api/jobs/${job}/tracking/poses/series?${new URLSearchParams({ sequence, track: String(track), format, ...(node ? { node } : {}), ...(raw ? { raw: "true" } : {}) })}`,
  poseExportUrl: (job: number, node?: string) => `/api/jobs/${job}/tracking/poses/export${node ? `?${new URLSearchParams({ node })}` : ""}`,
  poseJobs: () => request<PoseJob[]>("/pose-jobs"),
  actionRuns: (job: number, node?: string) => request<ActionRun[]>(`/jobs/${job}/tracking/actions${node ? `?${new URLSearchParams({ node })}` : ""}`),
  actions: (job: number, sequence?: string) => request<ActionResults>(`/jobs/${job}/actions?${new URLSearchParams({ windows: "false", ...(sequence ? { sequence } : {}) })}`),
  frameUrl: (job: number, sequence: string, f: number, maxSide = 1280) => `/api/jobs/${job}/tracking/frame?${new URLSearchParams({ sequence, f: String(f), max_side: String(maxSide) })}`,
  toAnnotation: (job: number, body: { dataset_id: number; sequence: string; node?: string; include_lost?: boolean; tolerance?: number }) =>
    post<{ item_id: number; dataset_id: number; project_id: number; tracks: number; keyframes: number; id_offset: number }>(`/jobs/${job}/tracking/to-annotation`, body),
};

export interface Installation {
  managed: boolean; version: string; installed: string; packages: string[];
  busy: string | null; result: { action: string; ok: boolean; text: string } | null;
}

/** One model of a comparison report (cvlib/fairness.py). Models with the same `group` have scores that compare. */
export interface CompareRow {
  id: number | null; label: string; kind: string; recipe: string | null; status: JobStatus; task: string | null; metric: string | null; score: string; paper_score: string;
  group: string | null; best: boolean; trial: boolean; seen?: boolean; external: boolean; epoch: number | null; gflops: number | null; size_text: string; speed_text: string;
  data: string; images: number | null; input: string | null; training: string | null; hardware: string | null; source: string; note: string | null;
  errors: Record<string, number> | null;
}
export interface CompareCheck { key: string; title: string; level: "bad" | "note" | "ok"; text: string; groups: { value: string; models: string }[] }
export interface Comparison { rows: CompareRow[]; checks: CompareCheck[] }

/** Studies: cvlib/study.py and cvlib/study_report.py. */
export interface StudySummary { id: number; name: string; recipe: string; created_at: number; study: boolean; jobs: Partial<Record<JobStatus, number>> }
export interface StudyParts {
  nodes: { id: string; type: string; group: string | null; out: string[]; without: string; problem: string }[];
  losses: { name: string; weight: number; without: string }[];
  augment: { name: string; value: unknown; without: string }[];
  settings: { key: string; value: unknown; without: string | null }[];
}
export interface NodeChange { type?: string; args?: Record<string, unknown> }
export interface VariantSpec { without?: string[]; set?: string[]; nodes?: Record<string, NodeChange>; recipe?: string }
export interface StopRule { after: number; margin: number; others: number }
export interface StudySpec { recipe: string; name?: string | null; seeds: number | number[]; baseline?: string; set?: string[]; variants: Record<string, VariantSpec>; stop?: StopRule | null }
export interface StudyPlan {
  jobs: number; errors: string[]; seeds: number[];
  variants: { name: string; params: number | null; changes: { part: string; value: unknown }[]; errors: string[]; warnings: string[] }[];
}
export interface StudyTest { mean: number; low: number | null; high: number | null; p: number | null; verdict: string; text: string }
export interface StudyJob { id: number; name: string; seed: number | null; status: JobStatus; value: number | null; progress: number | null; used: boolean; stop_reason: string; error: string }
export interface StudyMetric { name: string; better: "higher" | "lower"; percent: boolean; digits: number }
export interface StudyRow {
  name: string; baseline: boolean; params: number | null; jobs: StudyJob[]; total: number; used: number; stopped: number;
  metrics: Record<string, { n: number; mean: number; std: number | null; low: number | null; high: number | null }>;
  values: Record<string, number[]>; text: Record<string, string>; rank: Record<string, number>; seeds_test: StudyTest | null; samples_test: StudyTest | null;
}
export interface StudyTable {
  id: number; name: string; recipe: string; task: string | null; metric: string; better: "higher" | "lower"; baseline: string | null; study: boolean; finished: boolean;
  stop: StopRule | null; seeds: number[]; metrics: StudyMetric[]; parts: { part: string; cells: unknown[] }[]; rows: StudyRow[];
  samples: { name: string; better: "higher" | "lower"; n: number } | null; notes: string[];
}

const compareQuery = (jobs: number[], papers: string[], lang: string) => new URLSearchParams({ jobs: jobs.join(","), papers: papers.join(","), lang }).toString();

export const api = {
  system: () => request<SystemInfo>("/system"),
  recipes: () => request<Recipe[]>("/recipes"),
  recipeText: (id: string) => request<string>(`/recipes/${id}`),
  graphs: () => request<GraphSummary[]>("/graphs"),
  graph: (id: string, scale?: string | null, params = false) =>
    request<GraphInfo>(`/graphs/${id}?${new URLSearchParams({ ...(scale ? { scale } : {}), params: String(params) })}`),
  graphRaw: (id: string) => request<string>(`/graphs/${id}?raw=true`),
  validateGraph: (yaml: string, scale?: string | null, params = false) => post<GraphInfo>("/graph/validate", { yaml, scale, params }),
  tasks: () => request<TaskInfo[]>("/tasks"),
  components: () => request<Component[]>("/components"),
  files: (path: string, kind: FileKind) => request<FolderList>(`/files?${new URLSearchParams({ path, kind })}`),
  modules: () => request<{ enabled: boolean; sources: OwnSource[] }>("/modules"),
  addModule: (path: string) => post<OwnSource>("/modules", { path }),
  removeModule: (name: string) => request<void>(`/modules/${encodeURIComponent(name)}`, { method: "DELETE" }),
  experimentRecipe: (experiment: string, name: string, scene?: string) => post<Recipe>("/modules/recipes", { experiment, name, ...(scene ? { scene } : {}) }),
  tryRecipe: (recipe: string, overrides: string[]) => post<Trial>("/try", { recipe, overrides }),
  previewRecipe: (recipe: string, overrides: string[]) => post<InputPreview>("/preview", { recipe, overrides }),
  saveGraph: (name: string, yaml: string, overwrite = false) =>
    post<{ id: string; valid: boolean; issues: Issue[] }>("/graphs", { name, yaml, overwrite }),
  deriveRecipe: (base: string, graph: string, name: string, overwrite = false) => post<Recipe>("/recipes", { base, graph, name, overwrite }),
  external: () => request<ExternalRow[]>("/external"),
  externalData: () => request<ExternalData[]>("/external/data"),
  checkExternal: (body: ExternalBody) => post<ExternalCheck>("/external/check", body),
  addExternal: (body: ExternalBody) => post<Job>("/external", body),
  install: () => request<Installation>("/install"),
  latestVersion: () => request<{ version: string }>("/install/latest"),
  changeInstall: (action: "update" | "add" | "remove", pkg = "") => post<Installation>("/install", { action, package: pkg }),
  compare: (jobs: number[], papers: string[], lang: string) => request<Comparison>(`/compare?${compareQuery(jobs, papers, lang)}`),
  compareExportUrl: (jobs: number[], papers: string[], lang: string, format: "md" | "csv") => `/api/compare/export?${compareQuery(jobs, papers, lang)}&format=${format}`,
  leaderboard: () => request<LeaderRow[]>("/leaderboard"),
  runLeaderboard: (body: { recipes: string[]; kind: "eval" | "bench"; limit: number | null }) =>
    post<{ jobs: Job[]; errors: { recipe: string; error: string }[] }>("/leaderboard/run", body),
  weights: () => request<{ name: string; url: string; license: string; downloaded: boolean }[]>("/weights"),
  jobs: (opts: { status?: JobStatus[]; before?: number | null; limit?: number; sweep?: number } = {}) => {
    const q = new URLSearchParams();
    opts.status?.forEach((s) => q.append("status", s));
    if (opts.before) q.set("before", String(opts.before));
    if (opts.limit) q.set("limit", String(opts.limit));
    if (opts.sweep) q.set("sweep", String(opts.sweep));
    return request<{ jobs: Job[]; next: number | null }>(`/jobs?${q}`);
  },
  job: (id: number) => request<Job>(`/jobs/${id}`),
  addJob: (job: NewJob) => post<Job & { warnings?: string[] }>("/jobs", job),
  addSweep: (job: NewJob & { grid: Record<string, unknown[]> }) => post<{ sweep: { id: number }; jobs: Job[]; warnings?: string[] }>("/sweeps", job),
  studies: () => request<StudySummary[]>("/studies"),
  studyParts: (recipe: string, set: string[]) => {
    const q = new URLSearchParams({ recipe });
    set.forEach((s) => q.append("set", s));
    return request<StudyParts>(`/studies/parts?${q}`);
  },
  checkStudy: (study: StudySpec) => post<StudyPlan>("/studies/check", { study }),
  addStudy: (body: { study: StudySpec; gpus: number | null; priority: number | null; try_first: boolean }) => post<{ id: number; jobs: number }>("/studies", body),
  study: (id: number, lang: string) => request<StudyTable>(`/studies/${id}?lang=${lang}`),
  cancelStudy: (id: number) => post<{ cancelled: number }>(`/studies/${id}/cancel`, {}),
  studyExportUrl: (id: number, format: "tex" | "md" | "csv", lang: string, metrics: string[]) => {
    const q = new URLSearchParams({ format, lang });
    metrics.forEach((m) => q.append("metrics", m));
    return `/api/studies/${id}/export?${q}`;
  },
  scoreTest: (id: number) => post<Job>(`/jobs/${id}/test`, {}),
  action: (id: number, action: "pause" | "resume" | "cancel") => post<Job>(`/jobs/${id}/${action}`, {}),
  metrics: (id: number, after = 0) =>
    request<{ names: string[]; last: number; points: MetricPoint[] }>(`/jobs/${id}/metrics?after=${after}`),
  log: (id: number, offset: number) => request<{ text: string; offset: number }>(`/jobs/${id}/log?offset=${offset}`),
  upload: (file: Blob, name: string) => {
    const form = new FormData();
    form.append("file", file, name);
    return request<{ path: string; size: number; name: string }>("/uploads", { method: "POST", body: form });
  },
  // file names come from the user's images: "#", "?" and "%" must not end up as URL syntax
  /** The same video as pictures, for a browser without its codec. */
  playUrl: (id: number, name: string) => `/api/jobs/${id}/play/${name.split("/").map(encodeURIComponent).join("/")}`,
  fileUrl: (id: number, name: string) => `/api/jobs/${id}/files/${name.split("/").map(encodeURIComponent).join("/")}`,
  /** A text file of a job's folder; an ApiError when the server does not have it. */
  fileText: async (id: number, name: string) => {
    const res = await fetch(api.fileUrl(id, name));
    if (!res.ok) throw new ApiError(res.status, `${name}: ${res.statusText || res.status}`);
    return res.text();
  },
  result: (id: number) => request<Record<string, unknown>>(`/jobs/${id}/result`),
  classification: (id: number) => request<ClassificationReport>(`/jobs/${id}/classification`),
  sampleUrl: (id: number, index: number) => `/api/jobs/${id}/classification/samples/${index}`,
  segmentation: (id: number) => request<SegmentationReport>(`/jobs/${id}/segmentation`),
  report: (id: number) => request<TaskReport>(`/jobs/${id}/files/report.json`),
  keypoints: (id: number) => request<KeypointReport>(`/jobs/${id}/keypoints`),
  kptSampleUrl: (id: number, index: number) => `/api/jobs/${id}/keypoints/samples/${index}/image`,
  segSampleUrl: (id: number, index: number, kind: SegSampleKind) => `/api/jobs/${id}/segmentation/samples/${index}/${kind}`,
  streams: () => request<LiveStream[]>("/streams"),
  stream: (id: string) => request<LiveStream & { result: unknown }>(`/streams/${id}`),
  startStream: (body: NewStream) => post<LiveStream>("/streams", body),
  stopStream: (id: string) => post<LiveStream>(`/streams/${id}/stop`, {}),
  removeStream: (id: string) => request<void>(`/streams/${id}`, { method: "DELETE" }),
  predict: (file: Blob, recipe: string, weights: string, conf: number, boxes?: string, second?: Blob, overrides?: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("recipe", recipe);
    if (weights) form.append("weights", weights);
    if (boxes) form.append("boxes", boxes); // keypoint models: JSON [[x, y, w, h], ...] (none: the whole image)
    if (second) form.append("second", second); // optical flow: the second image
    if (overrides) form.append("overrides", overrides);
    form.append("conf", String(conf));
    return request<PredictResult>("/predict", { method: "POST", body: form });
  },
};

/** "a=1,2\nb=x" -> {a: [1, 2], b: ["x"]}; numbers stay numbers. */
export function parseGrid(text: string): Record<string, unknown[]> {
  const grid: Record<string, unknown[]> = {};
  for (const line of text.split("\n").map((l) => l.trim()).filter(Boolean)) {
    const eq = line.indexOf("=");
    if (eq <= 0) throw new Error(`expected key=v1,v2: ${line}`);
    const values = line.slice(eq + 1).split(",").map((v) => v.trim()).filter((v) => v !== "");
    if (!values.length) throw new Error(`no values: ${line}`);
    grid[line.slice(0, eq).trim()] = values.map((v) => (v !== "" && !Number.isNaN(Number(v)) ? Number(v) : v));
  }
  return grid;
}

/** Split a command-line string, honouring quotes. */
export function splitArgs(text: string): string[] {
  const out: string[] = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) out.push(m[1] ?? m[2] ?? m[3]);
  return out;
}

export type SegSampleKind = "image" | "gt" | "pred" | "error" | "overlay";
export interface SegResult {
  classes: { id: number; name: string; color: string; pixels: number; share: number }[];
  unlabelled: number;
  color_png: string; // base64 PNG of the colour mask at the image's size
}
/** The semantic segmentation report of a train or eval job (cvlib/engine/segment.py segmentation_report). */
export interface SegmentationReport {
  task: "semantic_seg";
  classes: { id: number; name: string; color: string }[];
  metrics: { mIoU: number; pixel_acc: number; mean_acc: number; val_loss?: number };
  per_class: { index: number; id: number; name: string; color: string; iou: number | null; acc: number | null; gt_pixels: number; pred_pixels: number; present: boolean }[];
  confusion: number[][];
  num_samples: number;
  samples: { index: number; image_id?: number; file?: string; width: number; height: number; pixel_acc: number; mIoU: number; labelled: number; errors: number; pred_file?: string }[];
  best_metric: string;
  epoch?: number;
  best_epoch?: number | null;
  miou_rule?: string;
  val_scan?: { valid: number; all_ignore: number; missing: number; invalid_pixels: number } | null;
  train_scan?: { valid: number; all_ignore: number; missing: number; invalid_pixels: number } | null;
}

/** One evaluated instance: ground truth [K, 3] (x, y, v), prediction [K, 3] (x, y, confidence) or null (no matched
 * detection), per-point error in pixels and whether it is within thr × norm. */
export interface KptSampleInstance {
  ann_id?: number; bbox: number[]; crop_box: number[]; gt: number[][]; pred: number[][] | null;
  errors: (number | null)[]; correct: (boolean | null)[]; norm: number; pck: number | null;
}
export interface KptSample {
  index: number; image_id?: number; file?: string; width: number; height: number; instances: KptSampleInstance[];
  pck: number | null; mean_error_px: number | null; misses: number;
}
/** The keypoint report of a train or eval job (cvlib/engine/keypoint.py keypoint_report). */
export interface KeypointReport {
  task: "keypoint";
  skeleton: Skeleton;
  metrics: Record<string, number>;
  per_keypoint: { index: number; name: string; PCK: number | null; counted: number; mean_error_px: number | null; visible: number; occluded: number }[];
  num_instances: number;
  num_samples: number;
  samples: KptSample[];
  best_metric: string;
  box_source: string;
  coordinates?: string;
  pck_rule: { thr: number; norm: string; counted: string; misses: string };
  oks: { sigmas: number[]; keypoints: string[]; area: string } | null;
  epoch?: number;
  best_epoch?: number | null;
  detections?: Record<string, unknown>;
}

/** The classification report of a train or eval job (cvlib/engine/classify.py classification_report). */
export interface ClassificationReport {
  task: "classify" | "action";
  classes: { id: number; name: string }[];
  metrics: { top1: number; macro_f1: number; segment_top1?: number; top5?: number; val_loss?: number };
  per_class: { index: number; id: number; name: string; support: number; predicted: number; precision: number; recall: number; f1: number }[];
  confusion: number[][];
  num_samples: number;
  predictions: { index: number; true: number; pred: number; score: number; true_score: number; top: [number, number][]; file?: string; image_id?: number; job?: number | null; node?: string | null; sequence?: string; track_id?: number; start_frame?: number; end_frame?: number; start_time?: number; end_time?: number; segment_start?: number; segment_end?: number; valid_ratio?: number }[];
  best_metric: string;
  epoch?: number;
  best_epoch?: number | null;
  train_counts?: number[];
  val_counts?: number[];
  // action models: the unit is a window; segments are the labelled ranges they were cut from
  unit?: "window";
  num_segments?: number;
  train_segments?: number[];
  val_segments?: number[];
  train_groups?: number;
  val_groups?: number;
  train_skipped?: Record<string, number>;
  val_skipped?: Record<string, number>;
  sequence?: Record<string, number | string>;
}
