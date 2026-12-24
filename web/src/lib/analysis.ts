// The analyses of cvlib/analysis: types and requests (cvlib/server/analysis_api.py).
import { ApiError, post, request, type Job } from "./api";

export type AnalysisKind = "robust" | "features" | "pictures"; // of models
export type OtherKind = "explore" | "profile"; // of data and trainings
export type Better = "higher" | "lower";

export interface RobustResult { name: string; group: string; values: (number | null)[]; mean: number | null; kept: number | null }
export interface RobustModel { name: string; task: string; metric: string; better: Better; percent: boolean; images: number; clean: number; results: RobustResult[]; mean?: number | null; kept?: number | null }
export interface Robustness { strengths: number[]; seed: number; limit: number | null; done: number; total: number; models: RobustModel[] }

export type Point = [number, number];
export interface FeatureModel {
  name: string; task: string; node: string; dims: number; pca: Point[]; explained: number[]; tsne: Point[];
  scores: (number | null)[] | null; scored_by: string | null; better: Better | null; neighbours: number | null;
}
export interface Sheets { files: string[]; size: number; columns: number; rows: number }
export interface Features { keys: string[]; labels: (number | null)[]; classes: string[]; sheets: Sheets | null; models: FeatureModel[] }

export interface Panel { image: string | null; text: string; score: number | null }
export interface PictureRow { key: string; input: Panel | null; truth: Panel | null; models: (Panel | null)[] }
export interface Pictures { models: { name: string; task: string; scored_by: string | null; better: Better }[]; rows: PictureRow[]; left_out: string[] }

export interface ExploredItem { key: string; split: string; text: string; path: string | null; item: number | null }
export interface Explored {
  features: { name: string; node: string | null; dims: number }; same: number; splits: { name: string; count: number; pool: boolean }[]; items: ExploredItem[]; sheets: Sheets | null;
  neighbours: number[][]; nearness: number[][]; groups: { items: number[]; splits: string[]; nearness: number; texts_differ: boolean }[]; leaked: Record<string, Record<string, number>>;
  blank: number[]; outliers: { item: number; score: number }[]; suggested: { item: number; distance: number | null }[]; like: { path: string; items: { item: number; nearness: number }[] } | null; notes: string[];
}

export type Stage = "read" | "prepare" | "to_device" | "forward" | "loss" | "backward" | "optimizer" | "save" | "other";
export interface Profiled {
  recipe: string; device: string; batch: number; accumulate: number; workers: number; amp: string; steps: number; step_seconds: number; samples_per_second: number;
  stages: { name: Stage; seconds: number; share: number }[]; bottleneck: Stage; workers_needed: number; checkpoint: { seconds: number; bytes: number };
  data: { read: number; prepare: number; samples: number; slow: { name: string; where: string; seconds: number; calls: number }[] };
  memory: { parts: { name: string; bytes: number }[]; peak: number | null; total: number | null };
  parts: { name: string; type: string; seconds: number; parameters: number; kept: number }[]; notes: string[];
}

export interface AnalysisSpec { analysis: AnalysisKind; name?: string; limit?: number; models: { name: string; recipe: string; weights: string; set?: string[] }[] }
export type AnalysisResult =
  | { spec: AnalysisSpec & { analysis: "robust" }; data: Robustness | null }
  | { spec: AnalysisSpec & { analysis: "features" }; data: Features | null }
  | { spec: AnalysisSpec & { analysis: "pictures" }; data: Pictures | null }
  | { spec: { analysis: "explore"; dataset?: number; recipe?: string }; data: Explored | null }
  | { spec: { analysis: "profile"; recipe: string }; data: Profiled | null };

export interface AnalysisOptions { corruptions: { name: string; group: string }[]; strengths: number[]; max_models: number; max_samples: number }

export interface FigureOptions {
  rows?: string[]; columns?: number[]; labels?: Record<string, string>; show_input?: boolean; show_truth?: boolean; values?: boolean; names?: boolean;
  crop?: number[] | null; crops?: Record<string, number[]>; width?: number; dpi?: number; font?: number; gap?: number;
}
export type FigureFormat = "png" | "svg" | "pdf";

export interface SampleRow { key: string; a: number; b: number; change: number }
export interface SampleComparison { name: string; better: Better; names: [string, string]; better_count: number; worse_count: number; same_count: number; mean: number; total: number; rows: SampleRow[] }

export interface ModelPart { id: string; type: string; shape: number[] | null; gradcam: string | null; attention: string | null }
export type HeatMethod = "gradcam" | "activation" | "attention";
export interface HeatMap { image: string; heat: string; width: number; height: number; node: string; grid: [number, number]; method: HeatMethod; target: string; notes: string[] }
export interface ExplainAsk { file: Blob; second?: Blob; recipe: string; weights: string; overrides?: string }

const form = (ask: ExplainAsk, more: Record<string, string | undefined> = {}) => {
  const f = new FormData();
  f.append("file", ask.file);
  if (ask.second) f.append("second", ask.second);
  const fields: Record<string, string | undefined> = { recipe: ask.recipe, weights: ask.weights, overrides: ask.overrides, ...more };
  Object.entries(fields).forEach(([k, v]) => { if (v) f.append(k, v); });
  return { method: "POST", body: f };
};

export const analysisApi = {
  options: () => request<AnalysisOptions>("/analysis/options"),
  add: (body: { analysis: AnalysisKind | OtherKind; jobs: number[]; options: Record<string, unknown> }) => post<Job>("/analysis", body),
  get: (id: number) => request<AnalysisResult>(`/analysis/${id}`),
  samples: (a: number, b: number) => request<SampleComparison>(`/compare/samples?a=${a}&b=${b}`),
  samplesCsv: (a: number, b: number) => `/api/compare/samples.csv?a=${a}&b=${b}`,
  parts: (ask: ExplainAsk) => request<{ parts: ModelPart[]; classes: string[] }>("/explain/parts", form(ask)),
  explain: (ask: ExplainAsk, node: string, method: HeatMethod, wanted: number | null) =>
    request<HeatMap>("/explain", form(ask, { node, method, wanted: wanted == null ? undefined : String(wanted) })),
  /** The file of a figure and the remarks about it. */
  figure: async (id: number, format: FigureFormat, options: FigureOptions): Promise<{ file: Blob; notes: string[] }> => {
    const res = await fetch(`/api/analysis/${id}/figure`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ format, options }) });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { detail?: unknown };
      throw new ApiError(res.status, typeof body.detail === "string" ? body.detail : res.statusText);
    }
    return { file: await res.blob(), notes: JSON.parse(decodeURIComponent(res.headers.get("X-Cvlib-Notes") ?? "%5B%5D")) as string[] };
  },
};

// ------------------------------------------------------------------ what the charts show
/** The score of a model over the strengths, the clean score first; `what` is a corruption, a group or "all". Averages are left
 * out as long as a part of them is missing. */
export function curve(m: RobustModel, strengths: number[], what: string): [number, number][] {
  const rows = m.results.filter((r) => what === "all" || r.name === what || r.group === what);
  const k = m.percent ? 100 : 1;
  const out: [number, number][] = [[0, m.clean * k]];
  strengths.forEach((s, i) => {
    const v = rows.map((r) => r.values[i]);
    if (v.length && v.every((x) => x != null)) out.push([s, ((v as number[]).reduce((a, b) => a + b, 0) / v.length) * k]);
  });
  return out;
}

export const MAX_COLOURS = 3; // dots lie anywhere beside each other: more colours could not be told apart by everyone

/** The classes with the most samples, which get a colour of their own; the others share a grey one. */
export function frequentClasses(labels: (number | null)[], most = MAX_COLOURS): number[] {
  const count = new Map<number, number>();
  labels.forEach((l) => { if (l != null) count.set(l, (count.get(l) ?? 0) + 1); });
  return [...count].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, most).map(([l]) => l).sort((a, b) => a - b);
}

/** Where sample `i` is on the sheets of small pictures. */
export function thumbAt(s: Sheets, i: number): { file: string; x: number; y: number } | null {
  const per = s.columns * s.rows;
  const file = s.files[Math.floor(i / per)];
  return file ? { file, x: (i % per % s.columns) * s.size, y: Math.floor((i % per) / s.columns) * s.size } : null;
}

/** A rectangle from two corners as shares of the picture, inside it; null when it is only a click. */
export function cropOf(a: Point, b: Point): number[] | null {
  const c = (v: number) => Math.min(1, Math.max(0, v));
  const [x1, x2] = [c(Math.min(a[0], b[0])), c(Math.max(a[0], b[0]))];
  const [y1, y2] = [c(Math.min(a[1], b[1])), c(Math.max(a[1], b[1]))];
  if (x2 - x1 < 0.02 || y2 - y1 < 0.02) return null;
  return [x1, y1, x2 - x1, y2 - y1].map((v) => Math.floor(v * 1000) / 1000);
}
