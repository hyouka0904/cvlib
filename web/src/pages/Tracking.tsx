// A pipeline run: progress while it runs (leave and come back at any time), then the tracked video with IDs,
// trails, ground truth and states, the track list, the error list (each error jumps to its frame), metrics,
// timings, outputs, a comparison with the other runs of a sweep, and sending tracks to the annotation tool.
// On pose tracks also: action labels of time segments and the recognised actions.
import { keepPreviousData, useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";

import { ActionDownloads, ActionPanel, LabelPanel, RecogniseDialog, SegmentTable, Timeline, useActionLabels, useActionRuns, type Range } from "../components/ActionPanels";
import { ImageResults } from "../components/ImageResults";
import { Modal } from "../components/Modal";
import { Bar, Button, Card, Empty, ErrorBox, Field, Loading, PageHeader, StatusBadge, Tag, compactCls, inputCls } from "../components/ui";
import { actionTags, classColor, reasonKey, trackingLink } from "../lib/actions";
import { ann } from "../lib/annotate";
import { ACTIVE, UNFINISHED, api, pipelines, type Job, type MetricRow, type PoseFrames, type PoseRow, type PoseSkeleton, type TrackError, type TrackingInfo } from "../lib/api";
import { drawFrame, drawPoses, processedFrame, stepFrame, summarize, trackAt, TrackIndex, trackColor, type DrawOpts, type PoseDrawOpts } from "../lib/tracking";
import { useJobMetrics } from "../lib/useJobMetrics";

// metric keys as TrackEval names them; FP / FN are the CLEAR counts
const MAIN = ["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "CLR_FP", "CLR_FN", "Frag"];
const LABEL: Record<string, string> = { CLR_FP: "FP", CLR_FN: "FN" };
const PCT = new Set(["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "LocA", "DetRe", "DetPr", "AssRe", "AssPr", "IDR", "IDP"]);
const fmtMetric = (k: string, v: MetricRow[string] | undefined) => (typeof v !== "number" ? "—" : PCT.has(k) ? (v * 100).toFixed(1) : String(Math.round(v)));
const ERROR_TYPES = ["id_switch", "lost_track", "fragmentation", "false_negative", "false_positive", "localization"] as const;

export function Tracking() {
  const { t } = useTranslation();
  const id = Number(useParams().id);
  const qc = useQueryClient();
  const job = useQuery({ queryKey: ["job", id], queryFn: () => api.job(id), refetchInterval: (q) => (q.state.data && UNFINISHED.includes(q.state.data.status) ? 2000 : false) });
  const j = job.data;
  const done = j?.status === "done";
  const info = useQuery({ queryKey: ["tracking", id], queryFn: () => pipelines.tracking(id), enabled: done, staleTime: Infinity });
  const cancel = useMutation({ mutationFn: () => api.action(id, "cancel"), onSuccess: () => void qc.invalidateQueries({ queryKey: ["job", id] }) });

  if (job.error) return <ErrorBox error={job.error} />;
  if (!j) return <Loading />;
  return (
    <>
      <div className="text-sm"><Link to="/pipelines">← {t("pipe.title")}</Link></div>
      <PageHeader title={`#${j.id} ${j.name}`} subtitle={t("trk.subtitle")}>
        <StatusBadge status={j.status} />
        <Link to={`/experiments/${j.id}`} className="text-sm">{t("trk.log")}</Link>
        {UNFINISHED.includes(j.status) && <Button onClick={() => cancel.mutate()} disabled={cancel.isPending}>{t("trk.cancel")}</Button>}
      </PageHeader>
      {!done && <Progress job={j} />}
      {info.error && <ErrorBox error={info.error} />}
      {done && !info.data && !info.error && <Loading />}
      {info.data && <Result job={j} info={info.data} />}
    </>
  );
}

function Progress({ job }: { job: Job }) {
  const { t } = useTranslation();
  const running = ACTIVE.includes(job.status);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!running) return;
    const h = window.setInterval(() => setTick((v) => v + 1), 2000);
    return () => window.clearInterval(h);
  }, [running]);
  const { points } = useJobMetrics(job.id);
  const last = points.filter((p) => p.name === "progress").at(-1);
  const fps = points.filter((p) => p.name === "fps").at(-1);
  const hasPreview = points.some((p) => p.name === "preview");
  const log = useQuery({ queryKey: ["job-log-tail", job.id], queryFn: () => api.log(job.id, -4000), enabled: job.status === "failed" || job.status === "cancelled" });
  return (
    <Card title={t("trk.progress")}>
      <div className="flex flex-col gap-3">
        {job.status === "queued" && <p className="m-0 text-sm text-muted">{t("trk.queued")}</p>}
        {job.restarts > 0 && <p role="status" className="m-0 rounded-md bg-gold-soft px-3 py-2 text-sm text-gold">{t("trk.restarted", { count: job.restarts })}</p>}
        {running && (
          <>
            <Bar value={last?.value ?? 0} />
            <div className="flex gap-4 text-sm text-muted"><span className="num">{Math.round((last?.value ?? 0) * 100)}%</span>{fps && <span className="num">{fps.value.toFixed(1)} fps</span>}<span>{t("trk.leave_ok")}</span></div>
            {hasPreview && <img src={`${api.fileUrl(job.id, "preview.jpg")}?t=${tick}`} alt={t("trk.preview")} className="max-h-96 self-start rounded-lg border border-line" onError={(e) => (e.currentTarget.style.visibility = "hidden")} onLoad={(e) => (e.currentTarget.style.visibility = "visible")} />}
          </>
        )}
        {(job.status === "failed" || job.status === "cancelled") && (
          <>
            {job.error && <p role="alert" className="m-0 text-sm text-red">{job.error}</p>}
            <pre className="m-0 max-h-72 overflow-auto rounded-lg bg-inner p-3 text-xs">{log.data?.text ?? ""}</pre>
          </>
        )}
      </div>
    </Card>
  );
}

function Result({ job, info }: { job: Job; info: TrackingInfo }) {
  const { t } = useTranslation();
  const [params, setParams] = useSearchParams();
  const seqs = info.sequences;
  const seq = seqs.find((s) => s.name === params.get("seq")) ?? seqs[0];
  const trackerIds = Object.keys(info.trackers);
  const node = trackerIds.includes(params.get("node") ?? "") ? params.get("node")! : trackerIds[0];
  const set = (k: string, v: string) => setParams((p) => { const n = new URLSearchParams(p); n.set(k, v); return n; }, { replace: true });
  const actions = Object.values(info.pipeline.nodes).some((n) => n.type === "action_output");
  const hasGt = !!info.evaluation?.sequences.includes(seq?.name ?? "") || !!info.errors[seq?.name ?? ""];

  return (
    <>
      {info.warnings.length > 0 && <Card title={t("trk.warnings")}><ul className="m-0 pl-5 text-sm text-gold">{info.warnings.map((w, i) => <li key={i}>{w.node && <code>[{w.node}] </code>}{w.message}</li>)}</ul></Card>}
      <div className="flex flex-wrap items-center gap-3">
        {seqs.length > 1 && (
          <label className="flex items-center gap-2 text-sm">{t("trk.sequence")}
            <select className={compactCls} value={seq.name} onChange={(e) => set("seq", e.target.value)}>{seqs.map((s) => <option key={s.name}>{s.name}</option>)}</select>
          </label>
        )}
        {trackerIds.length > 1 && (
          <label className="flex items-center gap-2 text-sm">{t("trk.tracker")}
            <select className={compactCls} value={node} onChange={(e) => set("node", e.target.value)}>{trackerIds.map((n) => <option key={n}>{n}</option>)}</select>
          </label>
        )}
      </div>
      {node && seq ? <Viewer key={`${seq.name}:${node}`} job={job.id} info={info} seq={seq.name} node={node} hasGt={hasGt} />
        : actions && seq ? <ActionRunResult key={seq.name} job={job.id} seq={seq.name} />
        : seqs.some((s) => s.is_video) ? <Empty>{t("trk.no_tracker")}</Empty> // a video run without a tracker: its files are below
          : <ImageResults job={job.id} info={info} />}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {node && <Metrics info={info} seq={seq?.name} />}
        <Timings info={info} />
      </div>
      <Outputs job={job.id} info={info} />
      {job.sweep_id != null && <SweepCompare sweep={job.sweep_id} current={job.id} />}
    </>
  );
}

function Viewer({ job, info, seq, node, hasGt }: { job: number; info: TrackingInfo; seq: string; node: string; hasGt: boolean }) {
  const { t } = useTranslation();
  const record = info.sequences.find((s) => s.name === seq)!;
  const names = info.trackers[node].class_names;
  const tracks = useQuery({ queryKey: ["tracks", job, seq, node], queryFn: () => pipelines.tracks(job, seq, node), staleTime: Infinity });
  const gt = useQuery({ queryKey: ["tracking-gt", job, seq], queryFn: () => pipelines.gt(job, seq), enabled: hasGt, staleTime: Infinity, retry: false });
  const errors = useQuery({ queryKey: ["tracking-errors", job, seq], queryFn: () => pipelines.errors(job, seq), enabled: hasGt, staleTime: Infinity, retry: false });
  // keypoints of these tracks (a track-keypoints pipeline): the JSON output fed by this tracker
  const poseNode = Object.entries(info.poses ?? {}).find(([, p]) => p.tracker === node)?.[0];
  const [rawPoints, setRawPoints] = useState(false); // a smoothed run keeps the points before smoothing
  const poses = useQuery({ queryKey: ["poses", job, seq, poseNode, rawPoints], queryFn: () => pipelines.poses(job, seq, poseNode, rawPoints), enabled: !!poseNode, staleTime: Infinity, placeholderData: keepPreviousData });
  const [skeletons, setSkeletons] = useState(true);
  const [minScore, setMinScore] = useState<number | null>(null);
  const index = useMemo(() => new TrackIndex(tracks.data?.frames ?? []), [tracks.data]);
  const summary = useMemo(() => summarize(tracks.data?.frames ?? []), [tracks.data]);
  // a link can open the page at a track and frame range (a misclassified window, a labelled video)
  const [params] = useSearchParams();
  const given = (k: string) => (params.get(k) == null || Number.isNaN(Number(params.get(k))) ? null : Number(params.get(k)));
  const opened: Range | null = given("start") != null && given("end") != null ? { start: given("start")!, end: given("end")! } : null;
  const [wanted, setFrame] = useState(given("frame") ?? record.start ?? 0);
  const frame = processedFrame(index.frames, wanted);
  const [playing, setPlaying] = useState(false);
  const [opts, setOpts] = useState<Omit<DrawOpts, "highlight" | "highlightGt">>({ ids: true, scores: false, trails: true, trailLength: 30, lost: false, gt: hasGt });
  const [focus, setFocus] = useState<{ ids: number[]; gt: number[] }>({ ids: given("track") != null ? [given("track")!] : [], gt: [] });
  const [send, setSend] = useState(false);
  const labels = useActionLabels(job, seq, poseNode, given("dataset"));
  const [chosenRun, setChosenRun] = useState<number | null>(given("actions"));
  const acts = useActionRuns(job, seq, poseNode, chosenRun);
  const [recognise, setRecognise] = useState(false);
  const [showActions, setShowActions] = useState(true);
  const tags = useMemo(() => (showActions && acts.results ? actionTags(acts.results.tracks, frame, t("act.unknown")) : undefined), [showActions, acts.results, frame, t]);

  useEffect(() => {
    if (!playing || !index.frames.length) return;
    const h = window.setInterval(() => setFrame((f) => {
      const n = stepFrame(index.frames, f, 1);
      if (n === f) setPlaying(false);
      return n;
    }), 1000 / Math.min(record.fps || 25, 30));
    return () => window.clearInterval(h);
  }, [playing, index, record.fps]);

  const videoRef = useRef<HTMLDivElement>(null);
  const jump = (f: number, ids: number[] = [], gtIds: number[] = []) => {
    setPlaying(false); setFrame(f); setFocus({ ids, gt: gtIds });
    // on narrow screens the lists sit below the video: bring the frame into view
    const r = videoRef.current?.getBoundingClientRect();
    if (r && (r.top < 0 || r.top > window.innerHeight * 0.5)) videoRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  };
  const draw: DrawOpts = { ...opts, highlight: new Set(focus.ids), highlightGt: new Set(focus.gt), tags };
  const pd = poses.data;
  const poseOpts: PoseDrawOpts | undefined = pd && skeletons
    ? { edges: pd.skeleton.edges, minScore: minScore ?? pd.min_score, highlight: draw.highlight, points: true } : undefined;
  const pick = (x: number, y: number) => {
    const id = trackAt(index, frame, x, y, opts.lost);
    setPlaying(false);
    setFocus({ ids: id == null ? [] : [id], gt: [] });
  };
  if (tracks.error) return <ErrorBox error={tracks.error} />;
  if (!tracks.data) return <Loading />;
  const lo = index.frames[0] ?? 0, hi = index.frames[index.frames.length - 1] ?? 0;

  const track = focus.ids[0] ?? null;
  const span = summary.find((s) => s.id === track);
  const classes = acts.results?.meta.classes ?? labels.current?.labels.map((l) => l.name) ?? [];
  const rows = [
    ...(opened && track === given("track") ? [{ label: t("act.opened"), bars: [{ ...opened, color: "#fc8181", text: `${opened.start}–${opened.end}` }] }] : []),
    ...(labels.current ? [{ label: t("act.row_labels"), bars: labels.segments.filter((s) => s.track_id === track).map((s) => {
      const l = labels.current!.labels.find((x) => x.id === s.label_id);
      return { start: s.start_frame, end: s.end_frame, color: l?.color ?? "#999", text: l?.name ?? t("act.removed_class") };
    }) }] : []),
    ...(acts.results ? [{ label: t("act.row_actions"), bars: (acts.results.tracks.find((x) => x.track_id === track)?.segments ?? []).map((s) => ({
      start: s.start_frame, end: s.end_frame, color: classColor(s.action, classes, labels.current?.labels), text: s.action ?? `${t("act.unknown")} (${t(reasonKey(s.reason))})`, faint: s.action == null })) }] : []),
  ];

  return (
    <div className="grid grid-cols-1 gap-4 2xl:grid-cols-[minmax(0,1fr)_380px]">
      <Card title={t("trk.video")} extra={<Button onClick={() => setSend(true)}>{t("trk.to_annotation")}</Button>}>
        <div ref={videoRef} className="flex scroll-mt-4 flex-col gap-3">
          <FrameCanvas job={job} seq={seq} frame={frame} width={record.width} height={record.height} index={index} opts={draw} gt={gt.data?.frames[String(frame)]} names={names} maxSide={960}
            poses={poseOpts ? pd?.frames[String(frame)] : undefined} poseOpts={poseOpts} onPick={pick} />
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={compactCls} onClick={() => jump(stepFrame(index.frames, frame, -1), focus.ids, focus.gt)} aria-label={t("trk.prev")}>◀</button>
            <button type="button" className={clsx(compactCls, "w-20")} onClick={() => setPlaying((p) => !p)}>{playing ? t("trk.pause") : t("trk.play")}</button>
            <button type="button" className={compactCls} onClick={() => jump(stepFrame(index.frames, frame, 1), focus.ids, focus.gt)} aria-label={t("trk.next")}>▶</button>
            <input type="range" min={lo} max={hi} value={frame} onChange={(e) => jump(Number(e.target.value), focus.ids, focus.gt)} aria-label={t("trk.frame")} className="min-w-40 flex-1" />
            <span className="num w-24 text-right text-sm" data-testid="frame-number">{t("trk.frame")} {frame}</span>
          </div>
          {poseNode && track != null && rows.length > 0 && <Timeline lo={lo} hi={hi} frame={frame} rows={rows} onPick={(f) => jump(f, focus.ids, focus.gt)} />}
          <div className="flex flex-wrap items-center gap-4 text-sm">
            {(["ids", "scores", "trails", "lost"] as const).map((k) => (
              <label key={k} className="flex items-center gap-1.5"><input type="checkbox" checked={opts[k]} onChange={(e) => setOpts((o) => ({ ...o, [k]: e.target.checked }))} />{t(`trk.show_${k}`)}</label>
            ))}
            {hasGt && <label className="flex items-center gap-1.5"><input type="checkbox" checked={opts.gt} onChange={(e) => setOpts((o) => ({ ...o, gt: e.target.checked }))} />{t("trk.show_gt")}</label>}
            {pd && <label className="flex items-center gap-1.5"><input type="checkbox" checked={skeletons} onChange={(e) => setSkeletons(e.target.checked)} data-testid="show-skeletons" />{t("trk.show_skeletons")}</label>}
            {pd?.smoothed && skeletons && <label className="flex items-center gap-1.5"><input type="checkbox" checked={rawPoints} onChange={(e) => setRawPoints(e.target.checked)} data-testid="raw-points" />{t("trk.raw_points")}</label>}
            {acts.results && <label className="flex items-center gap-1.5"><input type="checkbox" checked={showActions} onChange={(e) => setShowActions(e.target.checked)} data-testid="show-actions" />{t("act.show")}</label>}
            {pd && skeletons && (
              <label className="flex items-center gap-1.5" title={t("trk.kpt_min_score_hint")}>{t("trk.kpt_min_score")}
                <input type="number" min={0} max={1} step={0.05} value={minScore ?? pd.min_score} onChange={(e) => setMinScore(Math.min(1, Math.max(0, Number(e.target.value) || 0)))} className={clsx(compactCls, "h-8 w-20")} aria-label={t("trk.kpt_min_score")} />
              </label>
            )}
            <label className="flex items-center gap-1.5">{t("trk.trail_length")}
              <input type="number" min={2} max={1000} value={opts.trailLength} onChange={(e) => setOpts((o) => ({ ...o, trailLength: Math.max(2, Number(e.target.value) || 2) }))} className={clsx(compactCls, "h-8 w-20")} />
            </label>
            {(focus.ids.length > 0 || focus.gt.length > 0) && <button type="button" className="text-sm text-muted" onClick={() => setFocus({ ids: [], gt: [] })}>{t("trk.clear_focus")}</button>}
          </div>
          <Filmstrip job={job} seq={seq} frames={index.frames} frame={frame} record={record} index={index} opts={draw} gt={gt.data?.frames} names={names} onPick={(f) => jump(f, focus.ids, focus.gt)}
            poses={poseOpts ? pd?.frames : undefined} poseOpts={poseOpts} />
        </div>
      </Card>
      <div className="flex flex-col gap-4">
        <Card title={t("trk.tracks", { count: summary.length })}>
          <div className="max-h-80 overflow-y-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-muted">{["ID", t("trk.class"), t("trk.start"), t("trk.end"), t("trk.length")].map((h) => <th key={h} className="px-1.5 py-1 font-medium">{h}</th>)}</tr></thead>
              <tbody>
                {summary.map((s) => (
                  <tr key={s.id} onClick={() => jump(s.start, [s.id])} className={clsx("cursor-pointer hover:bg-hover", focus.ids.includes(s.id) && "bg-accent-soft")} data-testid={`track-${s.id}`}>
                    <td className="px-1.5 py-1"><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: trackColor(s.id) }} />{s.id}</td>
                    <td className="px-1.5 py-1">{names?.[s.cls] ?? s.cls}</td>
                    <td className="num px-1.5 py-1">{s.start}</td><td className="num px-1.5 py-1">{s.end}</td><td className="num px-1.5 py-1">{s.frames}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        {poseNode && <ActionPanel {...acts} track={track} frame={frame} labels={labels.current?.labels} onRun={() => setRecognise(true)} onChoose={setChosenRun} onJump={(f, id) => jump(f, [id])} />}
        {poseNode && <LabelPanel labels={labels} job={job} seq={seq} node={poseNode} track={track} frame={frame} span={span ? { start: span.start, end: span.end } : null} fps={record.fps} onJump={(f, id) => jump(f, [id])} />}
        {poseNode && <PosePanel job={job} seq={seq} node={poseNode} poses={pd} raw={rawPoints} error={poses.error} frame={frame} track={focus.ids[0] ?? null} names={names} index={index} />}
        {hasGt && <ErrorList events={errors.data?.events} error={errors.error} onPick={(e) => jump(e.frame, [e.pred_id, e.prev_pred_id].filter((v): v is number => v != null), e.gt_id != null ? [e.gt_id] : [])} />}
      </div>
      {poseNode && <RecogniseDialog open={recognise} onClose={() => setRecognise(false)} onQueued={() => setChosenRun(null)} job={job} seq={seq} node={poseNode} several={info.sequences.length > 1} />}
      <SendDialog open={send} onClose={() => setSend(false)} job={job} seq={seq} node={node} frame={frame}
        pose={poseNode && info.poses?.[poseNode].skeleton ? { node: poseNode, skeleton: info.poses[poseNode].skeleton, name: names?.[0] ?? "object" } : undefined} />
    </div>
  );
}

/** The page of an action recognition job: it has no video of its own, so its tracks link to the pose job. */
function ActionRunResult({ job, seq }: { job: number; seq: string }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const res = useQuery({ queryKey: ["actions", job, seq], queryFn: () => pipelines.actions(job, seq), staleTime: Infinity });
  if (res.error) return <ErrorBox error={res.error} />;
  if (!res.data) return <Loading />;
  const r = res.data, src = r.meta.source.job;
  return (
    <Card title={t("act.title")} extra={<ActionDownloads job={job} out={{ file: r.file, csv: r.csv }} />}>
      <p className="mt-0 mb-3 text-sm">{src != null ? <Link to={trackingLink(src, { sequence: seq, actions: job })} data-testid="act-source">{t("act.open_video", { job: src })} →</Link> : <span className="text-muted">{t("act.from_file", { file: r.meta.source.file })}</span>}</p>
      <div className="grid gap-4 xl:grid-cols-2">
        {r.tracks.map((tr) => (
          <section key={tr.track_id} className="rounded-lg border border-line p-3">
            <h3 className="m-0 mb-1 text-sm font-bold"><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: trackColor(tr.track_id) }} />#{tr.track_id}</h3>
            <SegmentTable track={tr} classes={r.meta.classes} onPick={(f) => { if (src != null) navigate(trackingLink(src, { sequence: seq, track: tr.track_id, actions: job, start: f, end: tr.segments.find((s) => s.start_frame === f)?.end_frame })); }} />
          </section>
        ))}
        {!r.tracks.length && <Empty>{t("act.no_tracks")}</Empty>}
      </div>
    </Card>
  );
}

function FrameCanvas({ job, seq, frame, width, height, index, opts, gt, names, maxSide, small, poses, poseOpts, onPick }: {
  job: number; seq: string; frame: number; width: number; height: number; index: TrackIndex; opts: DrawOpts;
  gt?: [number, number, number, number, number, number, number][]; names: string[] | null; maxSide: number; small?: boolean;
  poses?: PoseRow[]; poseOpts?: PoseDrawOpts; onPick?: (x: number, y: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [failed, setFailed] = useState(false);
  // small videos are shown larger (up to 3x); the frame is fetched at most at its own size
  const s = Math.min(small ? 1 : 3, maxSide / Math.max(width, height));
  useEffect(() => {
    const im = new Image();
    let alive = true;
    im.onload = () => { if (alive) { setImg(im); setFailed(false); } };
    im.onerror = () => { if (alive) setFailed(true); };
    im.src = pipelines.frameUrl(job, seq, frame, Math.max(64, Math.round(Math.max(width, height) * Math.min(s, 1))));
    return () => { alive = false; };
  }, [job, seq, frame, width, height, s]);
  useEffect(() => {
    const c = ref.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    ctx.clearRect(0, 0, c.width, c.height);
    if (img) ctx.drawImage(img, 0, 0, c.width, c.height);
    else { ctx.fillStyle = "#111"; ctx.fillRect(0, 0, c.width, c.height); }
    drawFrame(ctx, index, frame, s, small ? { ...opts, ids: false, scores: false, tags: undefined } : opts, gt, small ? null : names);
    if (poseOpts) drawPoses(ctx, poses, s, small ? { ...poseOpts, points: false } : poseOpts);
  }, [img, index, frame, s, opts, gt, names, small, poses, poseOpts]);
  const click = onPick && ((e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const k = (width * s) / r.width; // the canvas may be shown smaller than its pixel size
    onPick(((e.clientX - r.left) * k) / s, ((e.clientY - r.top) * k) / s);
  });
  return <canvas ref={ref} width={Math.round(width * s)} height={Math.round(height * s)} data-failed={failed || undefined} onClick={click}
    className={clsx("max-w-full rounded-lg border border-line bg-inner", !small && "self-start", onPick && "cursor-crosshair")} data-testid={small ? undefined : "track-canvas"} />;
}

/** The frames around the current one, with their boxes: what happened just before and after an error. */
function Filmstrip({ job, seq, frames, frame, record, index, opts, gt, names, onPick, poses, poseOpts }: {
  job: number; seq: string; frames: number[]; frame: number; record: TrackingInfo["sequences"][number]; index: TrackIndex; opts: DrawOpts;
  gt?: Record<string, [number, number, number, number, number, number, number][]>; names: string[] | null; onPick: (f: number) => void;
  poses?: Record<string, PoseRow[]>; poseOpts?: PoseDrawOpts;
}) {
  const { t } = useTranslation();
  const i = Math.max(0, frames.findIndex((f) => f >= frame));
  const around = frames.slice(Math.max(0, i - 2), i + 3);
  return (
    <div aria-label={t("trk.around")} className="flex gap-2 overflow-x-auto">
      {around.map((f) => (
        <button key={f} type="button" onClick={() => onPick(f)} className={clsx("flex shrink-0 flex-col items-center gap-1 rounded-lg border p-1", f === frame ? "border-accent" : "border-line")}>
          <FrameCanvas job={job} seq={seq} frame={f} width={record.width} height={record.height} index={index} opts={opts} gt={gt?.[String(f)]} names={names} maxSide={200} small poses={poses?.[String(f)]} poseOpts={poseOpts} />
          <span className="num text-[11px] text-muted">{f}</span>
        </button>
      ))}
    </div>
  );
}

/** The selected track's keypoints on the current frame, read from the run's JSON Lines file (the values the
 * export holds), with downloads of this track's series and of every track. */
function PosePanel({ job, seq, node, poses, raw, error, frame, track, names, index }: {
  job: number; seq: string; node: string; poses?: PoseFrames; raw: boolean; error: unknown; frame: number; track: number | null;
  names: string[] | null; index: TrackIndex;
}) {
  const { t } = useTranslation();
  const rows = poses?.frames[String(frame)];
  const row = track == null ? undefined : rows?.find((r) => r[0] === track);
  const trackRow = track == null ? undefined : index.at(frame).find((r) => r[0] === track);
  const kpts = poses?.skeleton.keypoints ?? [];
  const minScore = poses?.min_score ?? 0;
  return (
    <Card title={t("trk.pose_title")} extra={<a className="text-sm text-accent" href={pipelines.poseExportUrl(job, node)} download data-testid="pose-export">{t("trk.pose_download_all")}</a>}>
      {error ? <ErrorBox error={error} /> : !poses ? <Loading /> : track == null ? (
        <p className="m-0 text-sm text-muted">{t("trk.pose_pick")}</p>
      ) : (
        <div className="flex flex-col gap-2 text-sm" data-testid="pose-panel">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: trackColor(track) }} />
            <b data-testid="pose-track">#{track}</b>
            {trackRow && <span className="text-muted">{names?.[trackRow[6]] ?? trackRow[6]}</span>}
            <span className="num text-muted">{t("trk.frame")} {frame}</span>
            {row && <Tag tone={row[1] === "tracked" ? "accent" : "gold"}>{t(`trk.pose_state_${row[1] === "tracked" ? "tracked" : "lost"}`)}</Tag>}
            <a className="ml-auto text-accent" href={pipelines.poseSeriesUrl(job, seq, track, node, "csv", raw)} download data-testid="pose-track-csv">{t("trk.pose_download_track")}</a>
          </div>
          <p className="m-0 text-xs text-muted" data-testid="pose-source">{t("trk.pose_source", { file: poses.file, sequence: seq, frame, track })}</p>
          {!row ? <p className="m-0 text-muted" data-testid="pose-missing">{t("trk.pose_absent")}</p>
            : !row[2] ? <p className="m-0 text-muted" data-testid="pose-missing">{t("trk.pose_none", { reason: t(`trk.pose_reason_${row[3] ?? "none"}`, { defaultValue: row[3] ?? "" }) })}</p> : (
              <table className="w-full" data-testid="pose-table">
                <thead><tr className="text-left text-xs text-muted"><th className="font-medium">{t("trk.pose_keypoint")}</th><th className="text-right font-medium">x</th><th className="text-right font-medium">y</th><th className="text-right font-medium">{t("trk.pose_score")}</th></tr></thead>
                <tbody>
                  {kpts.map((n, j) => {
                    const [x, y, sc] = row[2]!.slice(3 * j, 3 * j + 3);
                    return (
                      <tr key={n} className={clsx(sc < minScore && "text-muted")} data-testid={`pose-kpt-${j}`}>
                        <td>{n}</td><td className="num text-right">{x.toFixed(2)}</td><td className="num text-right">{y.toFixed(2)}</td>
                        <td className="num text-right" title={sc < minScore ? t("trk.pose_below", { thr: minScore }) : undefined}>{sc.toFixed(3)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
        </div>
      )}
    </Card>
  );
}

function ErrorList({ events, error, onPick }: { events?: TrackError[]; error: unknown; onPick: (e: TrackError) => void }) {
  const { t } = useTranslation();
  const [type, setType] = useState<string>("");
  if (error) return <Card title={t("trk.errors")}><ErrorBox error={error} /></Card>;
  const counts = Object.fromEntries(ERROR_TYPES.map((k) => [k, (events ?? []).filter((e) => e.type === k).length]));
  const shown = (events ?? []).filter((e) => !type || e.type === type);
  return (
    <Card title={t("trk.errors")} tour="track-errors">
      <div className="mb-2 flex flex-wrap gap-1.5">
        <button type="button" onClick={() => setType("")} className={clsx("rounded-md border px-2 py-0.5 text-xs", !type ? "border-accent text-accent" : "border-line text-muted")}>{t("trk.all")} {events?.length ?? 0}</button>
        {ERROR_TYPES.map((k) => (
          <button key={k} type="button" onClick={() => setType(k)} className={clsx("rounded-md border px-2 py-0.5 text-xs", type === k ? "border-accent text-accent" : "border-line text-muted")}>{t(`trk.err_${k}`)} {counts[k]}</button>
        ))}
      </div>
      <ul className="m-0 flex max-h-96 list-none flex-col overflow-y-auto p-0 text-sm" data-testid="error-list">
        {shown.slice(0, 500).map((e, i) => (
          <li key={i}>
            <button type="button" onClick={() => onPick(e)} className="flex w-full items-center gap-2 rounded px-1.5 py-1 text-left hover:bg-hover">
              <Tag tone={e.type === "id_switch" || e.type === "false_positive" ? "red" : e.type === "localization" ? "blue" : "gold"}>{t(`trk.err_${e.type}`)}</Tag>
              <span className="num text-xs">{e.frame}{e.end > e.frame ? `–${e.end}` : ""}</span>
              <span className="truncate text-xs text-muted">
                {e.gt_id != null && `GT ${e.gt_id}`}{e.pred_id != null && ` → #${e.pred_id}`}{e.prev_pred_id != null && ` (${t("trk.was")} #${e.prev_pred_id})`}{e.class ? ` · ${e.class}` : ""}{e.iou != null ? ` · IoU ${e.iou}` : ""}
              </span>
            </button>
          </li>
        ))}
        {!shown.length && <li className="text-xs text-muted">{t("trk.no_errors")}</li>}
      </ul>
    </Card>
  );
}

export function Metrics({ info, seq }: { info: TrackingInfo; seq?: string }) {
  const { t } = useTranslation();
  const ev = info.evaluation;
  if (!ev) return <Card title={t("trk.metrics")}><p className="m-0 text-sm text-muted">{t("trk.no_gt")}</p></Card>;
  const shown = ev.sequences.length > 1 && seq ? ev.per_sequence[ev.sequences.indexOf(seq)] : undefined; // in the order of the names
  const rows: [string, MetricRow][] = [[t("trk.all_seqs"), ev.all], ...(seq && shown ? [[seq, shown] as [string, MetricRow]] : []), ...Object.entries(ev.per_class)];
  return (
    <Card title={t("trk.metrics")} extra={<span className="text-xs text-muted">{t("trk.metrics_hint")}</span>}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm" data-testid="metrics">
          <thead><tr className="text-left text-xs text-muted"><th className="px-1.5 py-1" />{MAIN.map((k) => <th key={k} className="px-1.5 py-1 font-medium">{LABEL[k] ?? k}</th>)}</tr></thead>
          <tbody>{rows.map(([name, m], i) => (
            <tr key={name} className={clsx(i === 0 && "font-bold")}><th scope="row" className="px-1.5 py-1 text-left font-medium">{name}</th>{MAIN.map((k) => <td key={k} className="num px-1.5 py-1">{fmtMetric(k, m[k])}</td>)}</tr>
          ))}</tbody>
        </table>
      </div>
    </Card>
  );
}

function Timings({ info }: { info: TrackingInfo }) {
  const { t } = useTranslation();
  const groups = Object.entries(info.timing.groups);
  return (
    <Card title={t("trk.timing")} extra={<span className="num text-xs text-muted">{t("trk.end_to_end", { fps: info.fps ?? "—", s: info.seconds })}</span>}>
      <table className="w-full text-sm" data-testid="timings">
        <thead><tr className="text-left text-xs text-muted">{[t("trk.stage"), "ms / frame", "fps", t("trk.seconds")].map((h) => <th key={h} className="px-1.5 py-1 font-medium">{h}</th>)}</tr></thead>
        <tbody>{groups.map(([g, v]) => (
          <tr key={g}>
            <th scope="row" className="px-1.5 py-1 text-left font-medium">{t(`trk.stage_${g || "other"}`, { defaultValue: g || "other" })}
              {g === "detector" && v.frames_cached ? <span className="ml-1 text-xs text-muted">({t("trk.cached", { n: v.frames_cached })})</span> : null}</th>
            <td className="num px-1.5 py-1">{v.ms_per_frame ?? "—"}</td><td className="num px-1.5 py-1">{v.fps ?? "—"}</td><td className="num px-1.5 py-1">{v.seconds}</td>
          </tr>
        ))}</tbody>
      </table>
    </Card>
  );
}

function Outputs({ job, info }: { job: number; info: TrackingInfo }) {
  const { t } = useTranslation();
  const links: [string, string][] = [];
  for (const [nid, o] of Object.entries(info.outputs)) {
    if (Array.isArray(o.files)) { if (o.files.length) links.push([`${nid} (${o.files.length})`, o.files[0]]); }
    else for (const [seq, rel] of Object.entries(o.files ?? {})) links.push([`${nid} · ${seq}`, rel]);
    if (o.file) links.push([nid, o.file]);
  }
  for (const [nid, tr] of Object.entries(info.trackers)) for (const [seq, rel] of Object.entries(tr.files)) links.push([`${nid} · ${seq} (jsonl)`, rel]);
  return (
    <Card title={t("trk.outputs")}>
      <ul className="m-0 flex list-none flex-wrap gap-x-5 gap-y-1.5 p-0 text-sm">
        {links.map(([label, rel]) => <li key={rel}><a href={api.fileUrl(job, `outputs/${rel}`)} download>{label}</a> <span className="text-xs text-muted">{rel}</span></li>)}
        <li><a href={api.fileUrl(job, "result.json")} download>result.json</a> <span className="text-xs text-muted">{t("trk.provenance")}</span></li>
      </ul>
    </Card>
  );
}

/** The runs of one sweep side by side (e.g. SORT vs ByteTrack, or a tracker parameter). */
function SweepCompare({ sweep, current }: { sweep: number; current: number }) {
  const { t } = useTranslation();
  const jobs = useQuery({ queryKey: ["jobs", "sweep", sweep], queryFn: () => api.jobs({ sweep, limit: 200 }) });
  const list = jobs.data?.jobs ?? [];
  const results = useQueries({ queries: list.map((j) => ({ queryKey: ["tracking", j.id], queryFn: () => pipelines.tracking(j.id), enabled: j.status === "done", staleTime: Infinity })) });
  return (
    <Card title={t("trk.sweep", { id: sweep })}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[720px] text-sm" data-testid="sweep-table">
          <thead><tr className="text-left text-xs text-muted">{[t("trk.run"), t("trk.changes"), "HOTA", "MOTA", "IDF1", "IDSW", "FP", "FN", "fps"].map((h) => <th key={h} className="px-1.5 py-1 font-medium">{h}</th>)}</tr></thead>
          <tbody>{list.map((j, i) => {
            const r = results[i]?.data;
            const m = r?.evaluation?.all;
            return (
              <tr key={j.id} className={clsx(j.id === current && "bg-accent-soft")}>
                <td className="px-1.5 py-1"><Link to={`/tracking/${j.id}`}>#{j.id}</Link> <StatusBadge status={j.status} /></td>
                <td className="px-1.5 py-1 font-mono text-xs">{j.overrides.join(" ")}</td>
                {["HOTA", "MOTA", "IDF1", "IDSW", "CLR_FP", "CLR_FN"].map((k) => <td key={k} className="num px-1.5 py-1">{fmtMetric(k, m?.[k])}</td>)}
                <td className="num px-1.5 py-1">{r?.fps ?? "—"}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
    </Card>
  );
}

/** Send this video's tracks to the annotation tool: as box tracks or, for a pose run, with their keypoints. */
function SendDialog({ open, onClose, job, seq, node, frame, pose }: {
  open: boolean; onClose: () => void; job: number; seq: string; node: string; frame: number; pose?: { node: string; skeleton: PoseSkeleton; name: string };
}) {
  const { t } = useTranslation();
  const projects = useQuery({ queryKey: ["projects"], queryFn: ann.projects, enabled: open });
  const [project, setProject] = useState<number | null>(null);
  const [dataset, setDataset] = useState<number | null>(null);
  const [lost, setLost] = useState(false);
  const [points, setPoints] = useState(!!pose);
  const kpt = points ? pose : undefined;
  const [newName, setNewName] = useState("");
  const fitting = (projects.data ?? []).filter((x) => (x.task || "detect") === (kpt ? "keypoint" : "detect"));
  const p = fitting.find((x) => x.id === project);
  const run = useMutation({
    mutationFn: async () => {
      let ds = dataset;
      if (project == null) {
        const created = await ann.createProject({ name: newName || `tracking-${job}`, labels: kpt ? [kpt.name] : [], tags: [], dataset: "videos", ...(kpt ? { task: "keypoint" as const, skeleton: { ...kpt.skeleton, flip_pairs: kpt.skeleton.flip_pairs ?? [] } } : {}) });
        ds = created.datasets?.[0]?.id ?? null;
      }
      if (kpt) return { video: (await ann.importPoses(ds!, { job_id: job, node: kpt.node, sequences: [seq] })).videos[0] };
      return { boxes: await pipelines.toAnnotation(job, { dataset_id: ds!, sequence: seq, node, include_lost: lost }) };
    },
  });
  const dsList = p?.datasets ?? [];
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { run.reset(); onClose(); } }} title={t("trk.to_annotation")}>
      {run.data ? (
        <div className="flex flex-col gap-3">
          <p role="status" className="m-0 text-sm">{run.data.boxes ? t("trk.sent", { tracks: run.data.boxes.tracks, keys: run.data.boxes.keyframes }) : t("trk.sent_points", { frames: run.data.video!.frames })}</p>
          {run.data.boxes && run.data.boxes.id_offset > 0 && <p className="m-0 text-xs text-muted">{t("trk.id_offset", { n: run.data.boxes.id_offset })}</p>}
          <Link to={run.data.boxes ? `/annotate/${run.data.boxes.item_id}` : `/annotate/${run.data.video!.item_id}?frame=${frame}`} className="inline-flex h-10 items-center self-start rounded-[10px] bg-accent px-4 text-sm font-bold text-accent-ink no-underline">{t("trk.open_annotation")}</Link>
        </div>
      ) : (
        <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
          {pose && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={points} onChange={(e) => { setPoints(e.target.checked); setProject(null); setDataset(null); }} />{t("trk.with_points")}</label>}
          <p className="m-0 text-xs text-muted">{t(kpt ? "trk.send_points_hint" : "trk.send_hint")}</p>
          <Field label={t("trk.project")} htmlFor="sd-project">
            <select id="sd-project" value={project ?? ""} onChange={(e) => { setProject(e.target.value ? Number(e.target.value) : null); setDataset(null); }} className={inputCls}>
              <option value="">{t("trk.new_project")}</option>
              {fitting.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
            </select>
          </Field>
          {project == null ? (
            <Field label={t("trk.project_name")} htmlFor="sd-name"><input id="sd-name" value={newName} onChange={(e) => setNewName(e.target.value)} placeholder={`tracking-${job}`} className={inputCls} /></Field>
          ) : (
            <Field label={t("trk.dataset")} htmlFor="sd-dataset">
              <select id="sd-dataset" value={dataset ?? ""} onChange={(e) => setDataset(e.target.value ? Number(e.target.value) : null)} className={inputCls}>
                <option value="">—</option>
                {dsList.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
              </select>
            </Field>
          )}
          {!kpt && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={lost} onChange={(e) => setLost(e.target.checked)} />{t("trk.include_lost")}</label>}
          {run.error != null && <ErrorBox error={run.error} />}
          <div className="flex justify-end gap-2"><Button type="button" onClick={onClose}>{t("common.cancel")}</Button>
            <Button type="submit" variant="primary" disabled={run.isPending || (project != null && dataset == null)}>{t("trk.send")}</Button></div>
        </form>
      )}
    </Modal>
  );
}
