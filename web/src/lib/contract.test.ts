// Every request of this interface, against what the server offers (src/contract.json, written by
// scripts/api_contract.py): a route, a parameter or a field that only one side knows fails here.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import contract from "../contract.json";
import { analysisApi } from "./analysis";
import { ann, ITEM_STATUSES } from "./annotate";
import { ACTIVE, api, pipelines, UNFINISHED, type JobKind, type JobStatus, type NewJob, type StudySpec } from "./api";
import { ApiError, API, request, socketUrl } from "./http";
import { useExternalOptions, useProjectOptions } from "./options";
import { scenesApi } from "./scenes";

vi.mock("@tanstack/react-query", () => ({ useQuery: (q: { queryFn: () => unknown }) => q.queryFn() }));

type Row = { query: Record<string, boolean>; body?: Record<string, boolean> | null };
const routes = Object.entries(contract.routes as Record<string, Row>).map(([key, row]) => {
  const [method, path] = key.split(" ");
  const parts = path.split(/(\{\w+\})/);
  return { key, method, row, fixed: parts.filter((p) => !p.startsWith("{")).join("").length, re: new RegExp(`^${parts.map((p) => (p === "{name}" || p === "{ref}" ? ".+" : p.startsWith("{") ? "[^/]+" : p.replace(/\./g, "\\."))).join("")}$`) };
}).sort((a, b) => b.fixed - a.fixed); // the route with more words of its own first, as the server lists them

let asked: { method: string; url: string; body: unknown }[] = [];
beforeEach(() => {
  asked = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => { asked.push({ method: init?.method ?? "GET", url, body: init?.body }); return new Response("{}", { headers: { "content-type": "application/json" } }); }));
});
afterEach(() => vi.unstubAllGlobals());

/** What is wrong with a request; empty when the server takes it. */
function problems({ method, url, body }: (typeof asked)[number]): string[] {
  const u = new URL(url, "http://x");
  if (/undefined|NaN|\[object/.test(url)) return [`${url}: an argument is missing in this test`];
  if (!u.pathname.startsWith(`${API}/`)) return [`${url}: not under ${API}`];
  const path = u.pathname.slice(API.length);
  const route = routes.find((r) => r.method === method && r.re.test(path));
  if (!route) return [`no route ${method} ${path}`];
  const { row, key } = route;
  const given = new Set(u.searchParams.keys());
  const out = [...given].filter((k) => !(k in row.query)).map((k) => `${key}: unknown parameter ${k}`);
  out.push(...Object.keys(row.query).filter((k) => row.query[k] && !given.has(k)).map((k) => `${key}: parameter ${k} is missing`));
  const fields = body instanceof FormData ? [...body.keys()] : typeof body === "string" ? Object.keys(JSON.parse(body) as object) : [];
  if (fields.length && !row.body) out.push(`${key} takes no fields: ${fields}`);
  else if (row.body && (typeof body === "string" || body instanceof FormData)) {
    out.push(...fields.filter((k) => !(k in row.body!)).map((k) => `${key}: unknown field ${k}`));
    out.push(...Object.keys(row.body).filter((k) => row.body![k] && !fields.includes(k)).map((k) => `${key}: field ${k} is missing`));
  } else if (row.body && Object.values(row.body).some(Boolean)) out.push(`${key}: no body`);
  return out;
}

const blob = new File(["x"], "a.png"), job: NewJob = { recipe: "r", kind: "train", name: "n", gpus: 0, priority: 1, overrides: [], extra_args: [] };
const study: StudySpec = { name: "s" } as StudySpec, mask = new Uint8Array(4);
const ask = { file: blob, recipe: "r", weights: "w", overrides: "", second: blob } as Parameters<typeof analysisApi.parts>[0];
const segment = { track_id: 1, start_frame: 0, end_frame: 2, label_id: 1 };
const all = <T extends object>(o: T): T => o; // every optional value given

/** Functions that need more than a number or a name, with everything they can send. */
const calls: { [group: string]: Record<string, () => unknown> } = {
  api: {
    graph: () => api.graph("builtin/models/x.yaml", "s", true), validateGraph: () => api.validateGraph("y", "s", true), files: () => api.files("/", "folder"),
    experimentRecipe: () => api.experimentRecipe("e", "n", "s"), tryRecipe: () => api.tryRecipe("r", []), previewRecipe: () => api.previewRecipe("r", []),
    saveGraph: () => api.saveGraph("n", "y", true), deriveRecipe: () => api.deriveRecipe("b", "g", "n", true),
    checkExternal: () => api.checkExternal({ spec: {}, limit: 1 }), addExternal: () => api.addExternal({ spec: {}, limit: 1 }), changeInstall: () => api.changeInstall("add", "x"),
    compare: () => api.compare([1, 2], ["p"], "en"), compareExportUrl: () => api.compareExportUrl([1], ["p"], "en", "md"),
    runLeaderboard: () => api.runLeaderboard({ recipes: ["r"], kind: "eval", limit: 1 }), jobs: () => api.jobs({ status: ["done"], before: 3, limit: 5, sweep: 1 }),
    addJob: () => api.addJob(job), addSweep: () => api.addSweep({ ...job, grid: {} }),
    studyParts: () => api.studyParts("r", ["a=1"]), checkStudy: () => api.checkStudy(study), addStudy: () => api.addStudy({ study, gpus: 1, priority: 1, try_first: true }),
    study: () => api.study(1, "en"), studyExportUrl: () => api.studyExportUrl(1, "tex", "en", ["AP"]), action: () => api.action(1, "pause"), metrics: () => api.metrics(1, 5), log: () => api.log(1, 0),
    upload: () => api.upload(blob, "a.png"), playUrl: () => api.playUrl(1, "a/b.mp4"), pictures: () => api.pictures(1, "a/b"), fileUrl: () => api.fileUrl(1, "a/b.json"), fileText: () => api.fileText(1, "a.json"),
    sampleUrl: () => api.sampleUrl(1, 2), kptSampleUrl: () => api.kptSampleUrl(1, 2), segSampleUrl: () => api.segSampleUrl(1, 2, "pred"),
    startStream: () => api.startStream(all({ source: "0", recipe: "r", weights: "w", conf: 0.3, loop: true })), streamUrl: () => { check(api.streamUrl("s", true)); return api.streamUrl("s", false); },
    predict: () => api.predict(blob, "r", "w", 0.3, "[]", blob, "a=1"),
  },
  pipelines: {
    fromTemplate: () => pipelines.fromTemplate("t", { job: 1, video: "v" }), validate: () => pipelines.validate({} as never, true),
    save: () => pipelines.save("p", { yaml: "y", overwrite: true, modified: 1 }), duplicate: () => pipelines.duplicate("p", "q"),
    run: () => pipelines.run({ name: "p", job_name: "j", overrides: [], priority: 1, grid: {} }),
    tracks: () => pipelines.tracks(1, "s", "n"), gt: () => pipelines.gt(1, "s"), errors: () => pipelines.errors(1, "s"), poses: () => pipelines.poses(1, "s", "n", true),
    poseSeriesUrl: () => pipelines.poseSeriesUrl(1, "s", 2, "n", "json", true), poseExportUrl: () => pipelines.poseExportUrl(1, "n"), actionRuns: () => pipelines.actionRuns(1, "n"), actions: () => pipelines.actions(1, "s"),
    frameUrl: () => pipelines.frameUrl(1, "s", 2), toAnnotation: () => pipelines.toAnnotation(1, { dataset_id: 1, sequence: "s", node: "n", include_lost: true, tolerance: 1 }),
  },
  ann: {
    createProject: () => ann.createProject({ name: "p", labels: [], tags: [], task: "detect", dataset: "d", skeleton: "coco" }), patchProject: () => ann.patchProject(1, { name: "p", labels: [], tags: [] }),
    createDataset: () => ann.createDataset(1, "d"), items: () => ann.items(1, { status: "done", after: 1, limit: 2, order: "unsure", q: "x", who: "me" }),
    importFolder: () => ann.importFolder(1, "/x", true), upload: () => ann.upload(1, [blob]), importFile: () => ann.importFile(1, blob, "coco", "append", true), exportUrl: () => ann.exportUrl(1, "coco", true, 2, true),
    stats: () => ann.stats(1, [2]), split: () => ann.split(1, "folder"), setSplit: () => ann.setSplit(1, { split: "val", group: "g", q: "x" }), assign: () => ann.assign(1, { names: ["a"], q: "x", status: "done", only_free: true }),
    second: () => ann.second(1, { share: 0.1, assignee: "a" }), differences: () => ann.differences(1, 2), actionDifferences: () => ann.actionDifferences(1, 2),
    settle: async () => { await ann.settle(1, 2, "first", true); return ann.settle(1, 2, "first"); }, unsettle: async () => { await ann.unsettle(1, true); return ann.unsettle(1); }, agreement: () => ann.agreement(1, 2),
    pending: () => ann.pending(1, true, 0.5, [1], [2]), snapshot: () => ann.snapshot(1, { name: "s", val_fraction: 0.2, seed: 1, frame_step: 2, include_partial: true, test_fraction: 0.1, group_by: "folder", also: [2] }),
    train: () => ann.train(1, { recipe: "r", name: "n", overrides: [], weights: "w", gpus: 1 }),
    prelabel: () => ann.prelabel(1, { recipe: "r", weights: "w", job_id: 1, conf: 0.3, mode: "all", stretch: 1, video_step: 2, item_id: 1, frame: 0, direction: "both" }),
    item: () => ann.item(1, "status=done&order=unsure&who=me", 3), save: () => ann.save(1, [], "done", 3), changeTrack: () => ann.changeTrack(1, { track_id: 1, to: 2, start: 0, end: 1 }),
    importPoses: () => ann.importPoses(1, { job_id: 1, node: "n", sequences: [], conf: 0.1 }), setStatus: () => ann.setStatus([1], "done"), deleteItems: () => ann.deleteItems([1]),
    segments: () => ann.segments(1, 2, "s", "n"), addSegment: () => ann.addSegment(1, { ...segment, job_id: 1, node: "n", sequence: "s" }), changeSegment: () => ann.changeSegment(1, segment),
    addSources: () => ann.addSources(1, { job_id: 1, node: "n", sequences: [] }), patchSource: () => ann.patchSource(1, { group: "g", accept: true, finished: true }),
    mask: () => ann.mask(1, "pending").catch(() => 0), saveMask: () => ann.saveMask(1, mask, "label", "done"), saveSegments: () => ann.saveSegments(1, mask, mask, { 1: 1 }, "done"),
    resolveFrames: () => ann.resolveFrames(1, { accept: true, start: 0, end: 1 }), frameMask: () => ann.frameMask(1, 2).catch(() => 0), saveFrameMask: () => ann.saveFrameMask(1, 2, mask), deleteFrameMask: () => ann.deleteFrameMask(1, 2),
    assistShape: () => ann.assistShape(1, [[1, 1, 1]], [0, 0, 1, 1], "polygon", 1), assist: () => ann.assist(1, [[1, 1, 1]], null, 1).catch(() => 0),
    maskPngUrl: () => ann.maskPngUrl(1, "pending", true), imageUrl: () => ann.imageUrl(1, 256), answerMaskUrl: () => ann.answerMaskUrl(1, 3), frameUrl: () => ann.frameUrl(1, 2),
  },
  analysisApi: {
    add: () => analysisApi.add({ analysis: "disturb" as never, jobs: [1], options: {} }), samples: () => analysisApi.samples(1, 2), samplesCsv: () => analysisApi.samplesCsv(1, 2), parts: () => analysisApi.parts(ask),
    explain: () => analysisApi.explain(ask, "n", "gradcam" as never, 1), figure: () => analysisApi.figure(1, "png" as never, {} as never),
  },
  scenesApi: {
    get: () => scenesApi.get("s", "v"), add: () => scenesApi.add({ source: "/x", name: "n", images: "i", every: 8, copy_photos: true, unit: "m" }), estimate: () => scenesApi.estimate({} as never), check: () => scenesApi.check("s", "v"),
    split: () => scenesApi.split("s", { every: 8, test: [], unused: [] }), exportTo: () => scenesApi.exportTo("s", { out: "/o", format: "nerfstudio", undistort: true, snapshot: "v" }),
    photo: () => scenesApi.photo("s", "a.png", { points: true, size: 100, snapshot: "v" }), points: () => scenesApi.points("s", "v").catch(() => 0),
    shape: async () => { await scenesApi.shape({ path: "/a.ply" } as never).catch(() => 0); return scenesApi.shape({ job: 1, file: "a.ply" } as never).catch(() => 0); }, raw: () => scenesApi.raw({ path: "/a.ply" } as never),
  },
};
/** A made address counts as a request for it. */
const check = (url: string) => asked.push({ method: "GET", url, body: undefined });

describe("the contract with the server", () => {
  const groups = { api, pipelines, ann, analysisApi, scenesApi } as unknown as Record<string, Record<string, (x: number) => unknown>>;
  it.each(Object.keys(groups))("%s asks only for what the server has", async (group) => {
    const wrong: string[] = [];
    for (const [name, fn] of Object.entries(groups[group])) {
      asked = [];
      const out = await (calls[group][name] ?? (() => fn(1)))();
      if (/Url$|^samplesCsv$|^photo$/.test(name)) check(out as string);
      if (!asked.length) wrong.push(`${group}.${name}: asked nothing`);
      wrong.push(...asked.flatMap(problems).map((p) => `${group}.${name}: ${p}`));
    }
    expect(wrong).toEqual([]);
    expect(Object.keys(calls[group]).filter((k) => !(k in groups[group]))).toEqual([]);
  });

  it("asks for the options", async () => {
    await Promise.all([useProjectOptions(), useExternalOptions(true)]);
    expect(asked.length).toBe(2);
    expect(asked.flatMap(problems)).toEqual([]);
  });

  it("notices a wrong request", () => {
    expect(problems({ method: "GET", url: "/api/nope", body: undefined })).toHaveLength(1);
    expect(problems({ method: "GET", url: "/api/jobs?statuss=done", body: undefined })).toHaveLength(1);
    expect(problems({ method: "POST", url: "/api/jobs", body: '{"recipee": "x"}' })).toHaveLength(2);
  });

  it("knows the same words", () => {
    const kinds: Record<JobKind, 1> = { train: 1, eval: 1, bench: 1, predict: 1, export: 1, prelabel: 1, pipeline: 1, track_eval: 1, external: 1, analyze: 1, cameras: 1 };
    const { waiting, active, stopped, final } = contract.job_statuses;
    const statuses: Record<JobStatus, 1> = { queued: 1, running: 1, pausing: 1, cancelling: 1, paused: 1, done: 1, failed: 1, cancelled: 1 };
    expect(Object.keys(kinds)).toEqual(contract.job_kinds);
    expect(Object.keys(statuses).sort()).toEqual([...waiting, ...active, ...stopped, ...final].sort());
    expect(ACTIVE).toEqual(active);
    expect(UNFINISHED).toEqual([...waiting, ...active, ...stopped]);
    expect(ITEM_STATUSES).toEqual(contract.item_statuses);
  });
});

describe("the way to the server", () => {
  it("is known in one file", () => {
    const files = Object.entries(import.meta.glob("../**/*.{ts,tsx}", { query: "?raw", import: "default", eager: true }) as Record<string, string>).filter(([f]) => !/\.test\.tsx?$|\/http\.ts$/.test(f));
    expect(files.length).toBeGreaterThan(50);
    const wrong = files.filter(([, text]) => /\bfetch\(|new WebSocket\((?!socketUrl)|["'`]\/api\b|XMLHttpRequest|EventSource/.test(text.replace(/\/\/.*$/gm, ""))).map(([f]) => f);
    expect(wrong).toEqual([]);
  });
  it("gives the server's reason for a refusal, and who changed an item", async () => {
    vi.stubGlobal("fetch", async () => new Response('{"detail": "no such folder"}', { status: 409, headers: { "x-changed-by": "%E5%B0%8F" } }));
    const e = await request("/x").catch((x: ApiError) => x) as ApiError;
    expect([e.status, e.message, e.by]).toEqual([409, "no such folder", "小"]);
    vi.stubGlobal("fetch", async () => new Response("<html>", { status: 502, statusText: "Bad Gateway" }));
    expect(((await request("/x").catch((x: ApiError) => x)) as ApiError).message).toBe("Bad Gateway");
  });
  it("turns the page's address into a WebSocket's", () => expect(socketUrl("/ws")).toBe("ws://localhost:3000/api/ws"));
});
