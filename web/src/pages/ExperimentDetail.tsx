import { useMutation, useQuery } from "@tanstack/react-query";
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router-dom";

import { AnalysisView } from "../components/AnalysisViews";
import { AnalyzeButton } from "../components/AnalyzeDialog";
import { LineChartView } from "../components/Chart";
import { ClassificationReportView } from "../components/ClassificationReport";
import { KeypointReportView } from "../components/KeypointReport";
import { SegmentationReportView } from "../components/SegmentationReport";
import { TaskReportView } from "../components/TaskReport";
import { Bar, Button, Card, Empty, ErrorBox, Loading, PageHeader, StatusBadge, Tag } from "../components/ui";
import { is3d, viewerUrl } from "../lib/scenes";
import { about } from "../lib/annotate";
import { api, ACTIVE, type Job } from "../lib/api";
import { eta, fmtDuration, fmtTime } from "../lib/format";
import { HIDDEN_METRICS, seriesOf, useJobMetrics } from "../lib/useJobMetrics";
import { JobActions } from "./Experiments";

const REPORTS = ["train", "eval", "external"]; // job kinds that write the reports of an evaluation

const ANALYSED = ["train", "eval"]; // job kinds whose model an analysis can take

const LOG_LIMIT = 400_000; // characters kept in the browser

function LogView({ job }: { job: Job }) {
  const { t } = useTranslation();
  const [text, setText] = useState("");
  const [follow, setFollow] = useState(true);
  const offset = useRef(-65536);
  const box = useRef<HTMLPreElement>(null);
  const live = ACTIVE.includes(job.status) || job.status === "queued";

  useEffect(() => {
    offset.current = -65536;
    setText("");
  }, [job.id]);

  useEffect(() => {
    let stop = false;
    let busy = false;
    const pull = async () => {
      if (busy) return; // a slow answer: asking for the same offset again would show its text twice
      busy = true;
      try {
        const res = await api.log(job.id, offset.current);
        if (stop) return;
        offset.current = res.offset;
        if (res.text) setText((old) => (old + res.text).slice(-LOG_LIMIT));
      } catch {
        /* the next poll retries */
      } finally {
        busy = false;
      }
    };
    void pull();
    if (!live) return () => { stop = true; };
    const timer = setInterval(pull, 2000);
    return () => { stop = true; clearInterval(timer); };
  }, [job.id, live]);

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [text, follow]);

  return (
    <Card title={t("exp.log")} extra={<label className="flex items-center gap-2 text-muted"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} className="h-4 w-4 accent-[var(--accent)]" />{t("exp.follow")}</label>}>
      <pre ref={box} tabIndex={0} className="m-0 max-h-[420px] min-h-24 overflow-auto rounded-[10px] bg-inner p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap text-text">{text || "—"}</pre>
    </Card>
  );
}

// AP / AP50 / AP75 share one chart; COCO's size- and recall-breakdowns stay behind "all metrics".
// Instance segmentation logs box metrics (AP, ...) and mask metrics (mask_AP, ...): two labelled charts.
const BOX_TASKS = ["detect", "instance_seg"];
const AP_MAIN = ["AP", "AP50", "AP75"];
const CLS_MAIN = ["top1", "macro_f1", "top5"]; // classification: accuracy metrics share one chart
const SEG_MAIN = ["mIoU", "pixel_acc", "mean_acc"]; // semantic segmentation
const KPT_MAIN = ["PCK", "PCK@0.05", "PCK@0.2", "PCK_visible"]; // keypoints: PCK at the thresholds share one chart
const MASK_MAIN = ["mask_AP", "mask_AP50", "mask_AP75"];
const SECONDARY = /^(mask_)?(AP[sml]|AR\w*)$/;

/** Charts for a run's metric names: box AP (and mask AP for instance segmentation) first, then losses, others, lr. */
export function metricCharts(names: string[], all: boolean, t: (k: string) => string): { title: string; names: string[] }[] {
  const rank = (n: string) => (n.includes("loss") || n === "total" ? 1 : n === "lr" ? 3 : 2);
  const rest = names.filter((n) => !AP_MAIN.includes(n) && !MASK_MAIN.includes(n) && !CLS_MAIN.includes(n) && !SEG_MAIN.includes(n) && !KPT_MAIN.includes(n) && (all || !SECONDARY.test(n)));
  rest.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  const out: { title: string; names: string[] }[] = [];
  const ap = AP_MAIN.filter((n) => names.includes(n));
  const mask = MASK_MAIN.filter((n) => names.includes(n));
  if (mask.length) out.push({ title: t("exp.mask_ap"), names: mask });
  if (ap.length) out.push({ title: mask.length ? t("exp.box_ap") : "AP", names: ap });
  const cls = CLS_MAIN.filter((n) => names.includes(n));
  if (cls.length) out.push({ title: t("exp.accuracy"), names: cls });
  const seg = SEG_MAIN.filter((n) => names.includes(n));
  if (seg.length) out.push({ title: t("exp.seg_chart"), names: seg });
  const kpt = KPT_MAIN.filter((n) => names.includes(n));
  if (kpt.length) out.push({ title: "PCK", names: kpt });
  const title = (n: string) => (n === "acc" ? t("exp.train_acc") : n); // classification: accuracy on training batches
  return out.concat(rest.map((n) => ({ title: title(n), names: [n] })));
}

function MetricsView({ job }: { job: Job }) {
  const { t } = useTranslation();
  const [all, setAll] = useState(false);
  const { points, loading, error } = useJobMetrics(job.id, ACTIVE.includes(job.status) || job.status === "queued");
  const names = useMemo(() => [...new Set(points.map((p) => p.name))].filter((n) => !HIDDEN_METRICS.has(n)), [points]);
  const charts = useMemo(() => metricCharts(names, all, t), [names, all, t]);
  const hidden = names.filter((n) => SECONDARY.test(n)).length;
  if (loading) return <Loading />;
  if (error) return <ErrorBox error={error} />;
  if (!charts.length) return job.kind === "predict" || job.kind === "external" || job.kind === "analyze" || job.kind === "cameras" || job.kind === "prelabel" ? null : <Card title={t("exp.metrics")}><Empty>{t("exp.no_metrics")}</Empty></Card>;
  return (
    <>
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {charts.map((c) => (
          <Card key={c.title} title={c.title}>
            <LineChartView series={c.names.length > 1 ? c.names.flatMap((n) => seriesOf(points, n, n)) : seriesOf(points, c.names[0])} height={220} />
          </Card>
        ))}
      </div>
      {hidden > 0 && <div><Button variant="ghost" onClick={() => setAll(!all)}>{all ? t("exp.fewer_metrics") : t("exp.all_metrics", { n: hidden })}</Button></div>}
    </>
  );
}

function Details({ job }: { job: Job }) {
  const { t, i18n } = useTranslation();
  const rows: [string, ReactNode][] = [
    [t("exp.recipe"), <code className="break-all">{job.recipe_id ?? job.recipe}</code>],
    [t("exp.kind"), t(`kind.${job.kind}`)],
    [t("exp.gpu"), job.gpu_ids.length ? job.gpu_ids.join(", ") : job.gpus ? `${job.gpus}` : "CPU"],
    [t("exp.priority"), job.priority],
    [t("exp.created"), fmtTime(job.created_at, i18n.language)],
    [t("exp.started"), fmtTime(job.started_at, i18n.language)],
    [t("exp.work_dir"), <code className="break-all">{job.work_dir}</code>],
    [t("exp.restarts"), job.restarts],
    [t("exp.exit_code"), job.exit_code ?? "—"],
  ];
  return (
    <Card title={t("exp.details")}>
      <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
        {rows.map(([k, v]) => (<Fragment key={k}><dt className="text-muted">{k}</dt><dd className="m-0 min-w-0">{v}</dd></Fragment>))}
      </dl>
      {job.overrides.length > 0 && <div className="mt-3 text-sm"><div className="mb-1 text-muted">{t("exp.overrides")}</div><code className="text-xs break-all">{job.overrides.join("  ")}</code></div>}
      {job.command && <div className="mt-3 text-sm"><div className="mb-1 text-muted">{t("exp.command")}</div><code className="block rounded-lg bg-inner p-2 text-xs break-all">{job.command.join(" ")}</code></div>}
    </Card>
  );
}

/** The files a predict job wrote into its work dir (outputs elsewhere cannot be served). */
export function predictOutput(command: string[] | null | undefined): { file: string; json: string | null } | null {
  if (!command) return null;
  const value = (flag: string) => {
    const i = command.indexOf(flag);
    if (i >= 0) return command[i + 1];
    return command.find((a) => a.startsWith(`${flag}=`))?.slice(flag.length + 1);
  };
  const name = (v: string | undefined) => v?.split(/[\\/]/).pop() || null;
  const file = name(value("--output"));
  return file ? { file, json: name(value("--save")) } : null;
}

const SHOWN = 24; // pictures of a folder at first, and how many more each time

function Pictures({ job, folder, names }: { job: number; folder: string; names: string[] }) {
  const { t } = useTranslation();
  const [count, setCount] = useState(SHOWN);
  if (!names.length) return <Empty>{t("exp.no_pictures")}</Empty>;
  return (
    <>
      <ul className="m-0 grid list-none grid-cols-2 gap-3 p-0 md:grid-cols-3 xl:grid-cols-4">
        {names.slice(0, count).map((n) => {
          const url = api.fileUrl(job, n), label = n.slice(folder.length + 1);
          return <li key={n}><a href={url} target="_blank" rel="noreferrer" className="block text-xs no-underline"><img src={url} alt={label} loading="lazy" className="aspect-video w-full rounded-lg bg-inner object-contain" /><span aria-hidden="true" className="mt-1 block truncate text-muted" title={label}>{label}</span></a></li>;
        })}
      </ul>
      {names.length > count && <div className="mt-3 flex justify-center"><Button onClick={() => setCount(count + SHOWN)}>{t("exp.more")}</Button></div>}
    </>
  );
}

function PredictOutput({ job }: { job: Job }) {
  const { t } = useTranslation();
  const out = predictOutput(job.command);
  const [pictures, setPictures] = useState(0); // > 0: the browser cannot decode the video, the server sends pictures
  const isVideo = !!out && /\.(mp4|avi|mov|mkv|webm|m4v)$/i.test(out.file);
  const shown = job.status === "done" && !!out;
  const list = useQuery({ queryKey: ["pictures", job.id, out?.file], queryFn: () => api.pictures(job.id, out!.file), enabled: shown && !isVideo });
  if (!shown) return null;
  const url = api.fileUrl(job.id, out.file);
  const names = list.data?.pictures;
  const oneFile = isVideo || names?.[0] === out.file; // otherwise a folder, which has no download
  return (
    <Card title={t("exp.result")} extra={<>{oneFile && <a href={url} download>{t("inf.download")}</a>}{out.json && <a href={api.fileUrl(job.id, out.json)} download>{t("inf.download_json")}</a>}</>}>
      {!isVideo ? list.error ? <ErrorBox error={list.error} /> : !names ? <Loading /> : oneFile ? <img src={url} alt={out.file} className="w-full rounded-xl" /> : <Pictures job={job.id} folder={out.file} names={names} /> : pictures === 0
        ? <video src={url} controls onError={() => setPictures(1)} className="w-full rounded-xl bg-inner" />
        : (
          <>
            <img src={`${api.playUrl(job.id, out.file)}?n=${pictures}`} alt={out.file} className="w-full rounded-xl bg-inner" />
            <p className="mb-0 flex items-center gap-3 text-xs text-muted"><Button onClick={() => setPictures((n) => n + 1)}>{t("inf.play_again")}</Button>{t("inf.codec_hint")}</p>
          </>
        )}
    </Card>
  );
}

export interface ErrorBreakdown {
  ap50: number;
  dap: Record<string, number>;
  special: { fp: number; fn: number };
  counts: Record<string, number>;
}
export const ERROR_TYPES = ["cls", "loc", "both", "dupe", "bkg", "miss"] as const;

/** Where the AP50 goes: one bar per error type, the AP gained if only that type were fixed. */
export function ErrorsCard({ errors }: { errors: ErrorBreakdown }) {
  const { t } = useTranslation();
  const top = Math.max(0.01, ...ERROR_TYPES.map((k) => errors.dap[k] ?? 0));
  return (
    <Card title={t("exp.errors")} extra={<span className="text-xs text-muted">AP50 {(errors.ap50 * 100).toFixed(1)}</span>}>
      <p className="mt-0 mb-3 text-[13px] text-muted">{t("exp.errors_hint")}</p>
      <ul className="m-0 flex list-none flex-col gap-1.5 p-0" aria-label={t("exp.errors")}>
        {ERROR_TYPES.map((k) => {
          const v = errors.dap[k] ?? 0;
          return (
            <li key={k} className="grid grid-cols-[7.5rem_1fr_3.5rem_4rem] items-center gap-2 text-sm" title={t(`exp.err_${k}_hint`)}>
              <span>{t(`exp.err_${k}`)}</span>
              <span className="h-2.5 rounded bg-inner"><span className="block h-full rounded bg-accent" style={{ width: `${(Math.max(0, v) / top) * 100}%` }} /></span>
              <span className="num text-right">+{(v * 100).toFixed(2)}</span>
              <span className="num text-right text-xs text-muted">{errors.counts[k] ?? 0}</span>
            </li>
          );
        })}
      </ul>
      <p className="mt-3 mb-0 text-xs text-muted">{t("exp.errors_special", { fp: (errors.special.fp * 100).toFixed(2), fn: (errors.special.fn * 100).toFixed(2) })}</p>
    </Card>
  );
}

/** Whether the job has written report ``name`` (older servers do not list artifacts: fall back to ``guess``). */
export function hasArtifact(job: Job, name: string, guess: boolean): boolean {
  return job.artifacts ? job.artifacts.includes(name) : guess;
}

function ErrorsView({ job }: { job: Job }) {
  const train = job.kind === "train";
  const res = useQuery({
    queryKey: ["errors", job.id],
    queryFn: async (): Promise<ErrorBreakdown | null> => {
      if (train) return api.fileText(job.id, "errors.json").then((s) => JSON.parse(s) as ErrorBreakdown, () => null);
      return ((await api.result(job.id)).errors as ErrorBreakdown | undefined) ?? null;
    },
    // a train job writes errors.json only for detectors whose final evaluation ran; an eval job keeps it in result.json
    enabled: job.status === "done" && (train ? hasArtifact(job, "errors.json", true) : REPORTS.includes(job.kind) && hasArtifact(job, "result.json", true)),
    retry: false,
  });
  return res.data ? <ErrorsCard errors={res.data} /> : null;
}

function ClassificationView({ job }: { job: Job }) {
  const res = useQuery({
    queryKey: ["classification", job.id, job.status],
    queryFn: () => api.classification(job.id),
    enabled: REPORTS.includes(job.kind) && job.status !== "queued"
      && hasArtifact(job, "classification.json", !job.task || job.task === "classify" || job.task === "action"),
    retry: false,
    refetchInterval: ACTIVE.includes(job.status) ? 30_000 : false,
  });
  return res.data ? <ClassificationReportView jobId={job.id} report={res.data} /> : null;
}

function SegmentationView({ job }: { job: Job }) {
  const res = useQuery({
    queryKey: ["segmentation", job.id, job.status, job.artifacts?.includes("segmentation.json")],
    queryFn: () => api.segmentation(job.id),
    enabled: REPORTS.includes(job.kind) && job.status !== "queued" && hasArtifact(job, "segmentation.json", job.task === "semantic_seg"),
    retry: false,
    refetchInterval: ACTIVE.includes(job.status) ? 30_000 : false,
  });
  return res.data ? <SegmentationReportView jobId={job.id} report={res.data} /> : null;
}

function KeypointView({ job }: { job: Job }) {
  const res = useQuery({
    queryKey: ["keypoints", job.id, job.status, job.artifacts?.includes("keypoints.json")],
    queryFn: () => api.keypoints(job.id),
    enabled: REPORTS.includes(job.kind) && job.status !== "queued" && hasArtifact(job, "keypoints.json", job.task === "keypoint"),
    retry: false,
    refetchInterval: ACTIVE.includes(job.status) ? 30_000 : false,
  });
  return res.data ? <KeypointReportView jobId={job.id} report={res.data} /> : null;
}

function KitView({ job }: { job: Job }) {
  const res = useQuery({
    queryKey: ["report", job.id, job.status, job.artifacts?.includes("report.json")],
    queryFn: () => api.report(job.id),
    enabled: REPORTS.includes(job.kind) && job.status !== "queued" && hasArtifact(job, "report.json", false),
    retry: false,
    refetchInterval: ACTIVE.includes(job.status) ? 30_000 : false,
  });
  return res.data ? <TaskReportView jobId={job.id} report={res.data} /> : null;
}

function ResultView({ job }: { job: Job }) {
  const { t } = useTranslation();
  const shown = ["eval", "bench", "export", "external"].includes(job.kind);
  const res = useQuery({ queryKey: ["result", job.id], queryFn: () => api.result(job.id), enabled: job.status === "done" && shown && hasArtifact(job, "result.json", true), retry: false });
  if (!shown || !res.data) return null; // the data can be there for another card
  const { provenance: _p, errors: _e, classification: _c, segmentation: _s, keypoints: _k, ...rest } = res.data as Record<string, unknown>;
  return (
    <Card title={t("exp.result")} extra={job.kind === "export" && <a href={api.fileUrl(job.id, "model.onnx")} download>{t("exp.download_onnx")}</a>}>
      {job.kind === "export" && <p className="mt-0 text-sm text-muted">{t("exp.onnx_hint")}</p>}
      <pre className="m-0 max-h-80 overflow-auto rounded-[10px] bg-inner p-3 font-mono text-xs">{JSON.stringify(rest, null, 2)}</pre>
    </Card>
  );
}

/** Where the result of a job is to be seen in 3-D. */
function SpaceView({ job }: { job: Job }) {
  const { t } = useTranslation();
  const found = job.kind === "cameras", shape = job.kind === "external" && job.task === "shape";
  const res = useQuery({ queryKey: ["result", job.id], queryFn: () => api.result(job.id), enabled: job.status === "done" && (found || shape), retry: false });
  const r = res.data as { scene?: string; external?: { file?: string }; data?: { shape?: string } } | undefined;
  const made = r?.external?.file, real = r?.data?.shape;
  const to = found && r?.scene ? `/scenes/${encodeURIComponent(r.scene)}` : shape && made && real && is3d(made) && is3d(real) ? viewerUrl({ path: made }, { path: real }) : null;
  return to ? <p className="m-0"><Link to={to}>{t(found ? "scene.open" : "three.both")} →</Link></p> : null;
}

/** What to do with a finished job: without it, a new user stands before curves and a log. */
export function NextSteps({ job }: { job: Job }) {
  const { t } = useTranslation();
  const labels = job.kind === "prelabel";
  const test = useMutation({ mutationFn: () => api.scoreTest(job.id) });
  const res = useQuery({ queryKey: ["result", job.id], queryFn: () => api.result(job.id), enabled: job.status === "done" && labels, retry: false });
  if (job.status !== "done") return null;
  if (labels) {
    const r = res.data as { items?: number; predictions?: number; mode?: string; task?: string; instances?: number; predicted_points?: number; predicted_pixels?: number } | undefined;
    const ds = job.extra_args[job.extra_args.indexOf("--dataset") + 1];
    if (!r || !ds || r.mode === "analyze") return null;
    const kpt = r.task === "keypoint", n = r.predictions ?? r.predicted_points ?? 0; // classes per pixel are not counted one by one
    const text = kpt && !r.instances ? "prelabel_no_boxes" : r.predicted_pixels ? "prelabel_masks" : n ? (kpt ? "prelabel_points" : "prelabel_found") : "prelabel_none";
    return (
      <Card title={t("exp.next")}>
        <p className="mt-0 text-sm">{t(`exp.${text}`, { n, items: r.items ?? 0, ...about(r.task) })}</p>
        <Link to={`/data/${ds}`}>{t("exp.to_dataset")} →</Link>
      </Card>
    );
  }
  if (job.kind !== "train") return null;
  return (
    <Card title={t("exp.next")}>
      <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
        <Link to={`/compare?jobs=${job.id}`}>{t("exp.next_compare")} →</Link>
        {job.recipe_id && job.task !== "action" && job.task !== "own" && <Link to={`/inference?job=${job.id}`}>{t("exp.next_try", about(job.task ?? undefined))} →</Link>}
        {job.has_test && !test.data && <button type="button" className="text-accent hover:underline" disabled={test.isPending} onClick={() => test.mutate()}>{t("exp.next_test")} →</button>}
        {test.data && <span role="status">{t("exp.test_queued")} <Link to={`/experiments/${test.data.id}`}>#{test.data.id}</Link></span>}
      </div>
      {job.has_test && <p className="mb-0 mt-2 text-xs text-muted">{t("exp.next_test_hint")}</p>}
      {test.error && <ErrorBox error={test.error} />}
    </Card>
  );
}

export function ExperimentDetail() {
  const { t } = useTranslation();
  const id = Number(useParams().id);
  const job = useQuery({ queryKey: ["job", id], queryFn: () => api.job(id), refetchInterval: (q) => (q.state.data && ACTIVE.includes(q.state.data.status) ? 10000 : false) });
  const [, tick] = useState(0);
  useEffect(() => { const h = setInterval(() => tick((n) => n + 1), 5000); return () => clearInterval(h); }, []);
  if (job.isLoading) return <Loading />;
  if (job.error || !job.data) return <ErrorBox error={job.error ?? "not found"} onRetry={() => job.refetch()} />;
  const j = job.data;
  const p = j.latest?.progress;
  const left = eta(j.started_at, p);
  const end = j.finished_at ?? (j.started_at ? Date.now() / 1000 : null);
  return (
    <>
      <div className="text-sm"><Link to="/experiments">← {t("exp.title")}</Link></div>
      <PageHeader title={`#${j.id} ${j.name}`} subtitle={[t(`kind.${j.kind}`), j.started_at && end ? fmtDuration(end - j.started_at, t) : null, left != null ? t("overview.eta", { t: fmtDuration(left, t) }) : null].filter(Boolean).join(" · ")}>
        {j.kind === "external" && <Tag tone="blue">{t("ext.tag")}</Tag>}
        <StatusBadge status={j.status} />
        {j.kind === "pipeline" && <Link to={`/tracking/${j.id}`} className="text-sm">{t("exp.open_tracking")}</Link>}
        {ANALYSED.includes(j.kind) && j.status === "done" && <AnalyzeButton jobs={[j]} />}
        <JobActions job={j} />
      </PageHeader>
      {p != null && <Bar value={p} />}
      {j.error && <ErrorBox error={j.error} />}
      {j.stop_reason && <p role="status" className="m-0 text-sm text-gold">{t("study.stopped", { why: j.stop_reason })}</p>}
      {j.sweep_id != null && j.kind !== "pipeline" && <p className="m-0 text-sm"><Link to={`/studies/${j.sweep_id}`}>{t("study.part_of")}</Link></p>}
      <SpaceView job={j} />
      <NextSteps job={j} />
      {/* the report of the task first: what came out, before the curves of how it got there */}
      <ClassificationView job={j} />
      <SegmentationView job={j} />
      <KeypointView job={j} />
      <KitView job={j} />
      {j.kind === "analyze" ? <AnalysisView job={j} /> : <MetricsView job={j} />}
      {(!j.task || BOX_TASKS.includes(j.task)) && <ErrorsView job={j} />}
      <ResultView job={j} />
      {j.kind === "predict" && <PredictOutput job={j} />}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[2fr_1fr]">
        <LogView job={j} />
        <Details job={j} />
      </div>
    </>
  );
}
