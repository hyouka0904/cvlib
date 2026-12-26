// Actions on the tracking page: labelling time segments of tracks, starting action recognition on this run's poses,
// and showing what was recognised for the selected track on the current frame.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { classColor, reasonKey, segmentAt, timeRange, trainJobsOf, type ActionResults, type ActionRun, type ActionTrack, type LabelSegment } from "../lib/actions";
import { ann, parseNames, type Label } from "../lib/annotate";
import { UNFINISHED, api, pipelines } from "../lib/api";
import { trackColor } from "../lib/tracking";
import { Modal } from "./Modal";
import { Button, Card, ErrorBox, Field, Loading, StatusBadge, Tag, compactCls, inputCls } from "./ui";

export interface Range { start: number; end: number }
interface Bar extends Range { color: string; text: string; faint?: boolean }

/** Rows of coloured ranges over the frames of the video, with the current frame; a click jumps there. */
export function Timeline({ lo, hi, frame, rows, onPick }: { lo: number; hi: number; frame: number; rows: { label: string; bars: Bar[] }[]; onPick: (f: number) => void }) {
  const n = Math.max(1, hi - lo + 1);
  const at = (f: number) => `${((f - lo) / n) * 100}%`;
  return (
    <div className="flex flex-col gap-1" data-testid="action-timeline">
      {rows.map((r) => (
        <div key={r.label} className="flex items-center gap-2 text-xs">
          <span className="w-24 shrink-0 truncate text-muted" title={r.label}>{r.label}</span>
          <div className="relative h-6 min-w-0 flex-1 cursor-pointer overflow-hidden rounded bg-inner" onClick={(e) => {
            const b = e.currentTarget.getBoundingClientRect();
            onPick(Math.min(hi, lo + Math.floor(((e.clientX - b.left) / b.width) * n)));
          }}>
            {r.bars.map((b) => (
              <span key={`${b.start}-${b.text}`} title={`${b.text} · ${b.start}–${b.end}`} className={clsx("absolute inset-y-0.5 overflow-hidden rounded px-1 leading-5 whitespace-nowrap", b.faint ? "border border-dashed border-line2 text-muted" : "text-black")}
                style={{ left: at(b.start), width: `${((b.end - b.start + 1) / n) * 100}%`, background: b.faint ? undefined : b.color }}>{b.text}</span>
            ))}
            <span className="pointer-events-none absolute inset-y-0 w-0.5 bg-text" style={{ left: at(frame + 0.5) }} />
          </div>
        </div>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------- labels

const REMEMBER = "cvlib.action-dataset";

/** The action dataset segments are saved to: chosen on this page, kept for the next one. */
export function useActionLabels(job: number, seq: string, node: string | undefined, initial: number | null) {
  const [dataset, choose] = useState<number | null>(() => initial ?? (Number(localStorage.getItem(REMEMBER)) || null));
  const projects = useQuery({ queryKey: ["ann", "projects"], queryFn: ann.projects, enabled: !!node });
  const list = (projects.data ?? []).filter((p) => p.task === "action").flatMap((p) => (p.datasets ?? []).map((d) => ({ id: d.id, name: `${p.name} / ${d.name}`, labels: p.labels })));
  const current = list.find((d) => d.id === dataset);
  const segments = useQuery({ queryKey: ["ann", "segments", current?.id, job, seq, node], queryFn: () => ann.segments(current!.id, job, seq, node), enabled: !!node && !!current });
  useEffect(() => { if (current) localStorage.setItem(REMEMBER, String(current.id)); }, [current?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  return { list, current, setDataset: choose, source: segments.data?.source ?? null, segments: segments.data?.segments ?? [], error: projects.error ?? segments.error, loading: projects.isLoading };
}
export type ActionLabels = ReturnType<typeof useActionLabels>;

function NewDataset({ onCreated, onCancel }: { onCreated: (id: number) => void; onCancel?: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const [classes, setClasses] = useState("");
  const create = useMutation({
    mutationFn: () => ann.createProject({ name: name.trim(), labels: parseNames(classes), tags: [], task: "action", dataset: "default" }),
    onSuccess: async (p) => { await qc.invalidateQueries({ queryKey: ["ann", "projects"] }); if (p.datasets?.[0]) onCreated(p.datasets[0].id); },
  });
  return (
    <form className="flex flex-col gap-3" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
      <p className="m-0 text-xs text-muted">{t("act.new_hint")}</p>
      <Field label={t("data.project_name")} htmlFor="act-name"><input id="act-name" required value={name} onChange={(e) => setName(e.target.value)} className={inputCls} /></Field>
      <Field label={t("act.classes")} htmlFor="act-classes"><input id="act-classes" required value={classes} onChange={(e) => setClasses(e.target.value)} placeholder="wave, sit_down, stand_up" className={inputCls} /></Field>
      {create.error && <ErrorBox error={create.error} />}
      <div className="flex justify-end gap-2">
        {onCancel && <Button type="button" variant="ghost" onClick={onCancel}>{t("common.cancel")}</Button>}
        <Button type="submit" variant="primary" disabled={!name.trim() || parseNames(classes).length < 2 || create.isPending}>{t("common.create")}</Button>
      </div>
    </form>
  );
}

/** Label time segments of the selected track: start and end frame (both included), class, save; edit or delete. */
export function LabelPanel({ labels, job, seq, node, track, frame, span, fps, onJump }: {
  labels: ActionLabels; job: number; seq: string; node: string; track: number | null; frame: number; span: Range | null; fps: number; onJump: (f: number, track: number) => void;
}) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [adding, setAdding] = useState(false);
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [label, setLabel] = useState<number | null>(null);
  const [editing, setEditing] = useState<LabelSegment | null>(null);
  const d = labels.current;
  const refresh = () => qc.invalidateQueries({ queryKey: ["ann"] });
  const clear = () => { setEditing(null); setStart(""); setEnd(""); };
  const target = editing?.track_id ?? track;
  const save = useMutation({
    mutationFn: () => {
      const body = { track_id: target!, start_frame: Number(start), end_frame: Number(end), label_id: label! };
      return editing ? ann.changeSegment(editing.id, body) : ann.addSegment(d!.id, { ...body, job_id: job, node, sequence: seq });
    },
    onSuccess: () => { clear(); void refresh(); },
  });
  const remove = useMutation({ mutationFn: (s: LabelSegment) => ann.deleteSegment(s.id), onSuccess: (_, s) => { if (editing?.id === s.id) clear(); void refresh(); } });
  const finish = useMutation({ mutationFn: (finished: boolean) => ann.patchSource(labels.source!.id, { finished }), onSuccess: refresh });
  const name = (id: number) => d?.labels.find((l) => l.id === id);
  const chosen = d?.labels.some((l) => l.id === label);
  const valid = target != null && start !== "" && end !== "" && Number(end) >= Number(start) && chosen;
  return (
    <Card title={t("act.label_title")} extra={d && <Link to={`/data/${d.id}`} className="text-sm" data-testid="act-open-dataset">{t("act.open_dataset")}</Link>}>
      <div className="flex flex-col gap-3 text-sm" data-testid="label-panel">
        {labels.error ? <ErrorBox error={labels.error} /> : labels.loading ? <Loading /> : adding || !labels.list.length ? (
          <NewDataset onCreated={(id) => { labels.setDataset(id); setAdding(false); }} onCancel={labels.list.length ? () => setAdding(false) : undefined} />
        ) : (
          <>
            <div className="flex gap-2">
              <select value={d?.id ?? ""} onChange={(e) => { labels.setDataset(Number(e.target.value) || null); clear(); }} aria-label={t("act.dataset")} className={clsx(compactCls, "min-w-0 flex-1")}>
                <option value="">{t("act.choose_dataset")}</option>
                {labels.list.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
              </select>
              <Button onClick={() => setAdding(true)}>{t("act.new_dataset")}</Button>
            </div>
            {labels.source && labels.source.state !== "ok" && <p role="status" className="m-0 rounded-lg bg-gold-soft px-3 py-2 text-xs text-gold">{t(`act.state_${labels.source.state}`)}</p>}
            {d && (
              <form className="flex flex-col gap-2.5" onSubmit={(e) => { e.preventDefault(); if (valid) save.mutate(); }}>
                {target == null ? <p className="m-0 text-muted">{t("act.pick_track")}</p> : (
                  <div className="flex items-center gap-2">
                    <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: trackColor(target) }} /><b data-testid="act-track">#{target}</b>
                    {span && !editing && <span className="num text-xs text-muted">{t("act.track_span", { a: span.start, b: span.end })}</span>}
                    {editing && <Tag tone="blue">{t("act.editing")}</Tag>}
                  </div>
                )}
                <div className="grid grid-cols-2 gap-2">
                  {([["start", start, setStart], ["end", end, setEnd]] as const).map(([k, v, set]) => (
                    <div key={k} className="flex items-end gap-1.5">
                      <label className="flex min-w-0 flex-1 flex-col gap-1 text-xs text-muted">{t(`act.${k}`)}
                        <input type="number" min={0} value={v} onChange={(e) => set(e.target.value)} className={clsx(compactCls, "h-8 w-full")} data-testid={`act-${k}`} />
                      </label>
                      <button type="button" onClick={() => set(String(frame))} className={clsx(compactCls, "h-8 shrink-0")} title={t("act.use_frame", { frame })} data-testid={`act-${k}-here`}>← {frame}</button>
                    </div>
                  ))}
                </div>
                <p className="m-0 text-xs text-muted">{t("act.inclusive")}{valid && ` ${timeRange({ start_frame: Number(start), end_frame: Number(end) }, fps)}`}</p>
                <div role="radiogroup" aria-label={t("act.class")} className="flex flex-wrap gap-1.5">
                  {d.labels.map((l) => (
                    <button key={l.id} type="button" role="radio" aria-checked={label === l.id} onClick={() => setLabel(l.id)} className={clsx("flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs", label === l.id ? "border-accent text-text" : "border-line text-muted")}>
                      <span className="h-2 w-2 rounded-full" style={{ background: l.color }} />{l.name}
                    </button>
                  ))}
                </div>
                {(save.error ?? remove.error) && <ErrorBox error={save.error ?? remove.error} />}
                <div className="flex gap-2"><Button type="submit" variant="primary" disabled={!valid || save.isPending} data-testid="act-save">{t(editing ? "act.save_change" : "act.add_segment")}</Button>
                  {editing && <Button type="button" variant="ghost" onClick={clear}>{t("common.cancel")}</Button>}</div>
              </form>
            )}
            {labels.source && (
              <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={labels.source.finished} disabled={finish.isPending} onChange={(e) => finish.mutate(e.target.checked)} data-testid="act-finished" />{t("act.finish")}</label>
            )}
            {finish.error && <ErrorBox error={finish.error} />}
            {d && (
              <ul className="m-0 flex max-h-64 list-none flex-col overflow-y-auto p-0" data-testid="label-list">
                {!labels.segments.length && <li className="text-xs text-muted">{t("act.no_segments")}</li>}
                {labels.segments.map((s) => (
                  <li key={s.id} className={clsx("flex items-center gap-2 rounded px-1.5 py-1", s.track_id === track && "bg-accent-soft")}>
                    <button type="button" onClick={() => onJump(s.start_frame, s.track_id)} className="flex min-w-0 flex-1 items-center gap-2 text-left">
                      <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: name(s.label_id)?.color ?? "var(--line2)" }} />
                      <span className="num shrink-0">#{s.track_id}</span><span className="truncate">{name(s.label_id)?.name ?? t("act.removed_class")}</span>
                      <span className="num ml-auto shrink-0 text-xs text-muted">{s.start_frame}–{s.end_frame}</span>
                    </button>
                    <button type="button" className="text-xs text-accent" onClick={() => { setEditing(s); setStart(String(s.start_frame)); setEnd(String(s.end_frame)); setLabel(s.label_id); onJump(s.start_frame, s.track_id); }}>{t("act.edit")}</button>
                    <button type="button" className="text-xs text-muted" aria-label={t("act.delete_segment", { track: s.track_id, a: s.start_frame, b: s.end_frame })} onClick={() => remove.mutate(s)}>×</button>
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------------------- recognition

/** The recognition runs on this job's poses and the results of the chosen one (default: the newest finished). */
export function useActionRuns(job: number, seq: string, node: string | undefined, chosen: number | null) {
  const runs = useQuery({
    queryKey: ["action-runs", job, node], queryFn: () => pipelines.actionRuns(job, node), enabled: !!node,
    refetchInterval: (q) => (q.state.data?.some((r) => UNFINISHED.includes(r.status)) ? 1500 : false),
  });
  const usable = (runs.data ?? []).filter((r) => r.outputs.length && (r.sequence == null || r.sequence === seq));
  const run = usable.find((r) => r.id === chosen) ?? usable[0];
  const results = useQuery({ queryKey: ["actions", run?.id, seq], queryFn: () => pipelines.actions(run!.id, seq), enabled: !!run, staleTime: Infinity });
  return { runs: runs.data ?? [], usable, run, results: results.data, error: runs.error ?? results.error };
}

export function RecogniseDialog({ open, onClose, onQueued, job, seq, node, several }: { open: boolean; onClose: () => void; onQueued?: () => void; job: number; seq: string; node: string; several: boolean }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: open });
  const jobs = useQuery({ queryKey: ["jobs", "train-done"], queryFn: () => api.jobs({ status: ["done"], limit: 200 }), enabled: open });
  const models = recipes.data ? ["action", "video", "interaction"].flatMap((k) => trainJobsOf(jobs.data?.jobs, recipes.data, k)).filter((j, i, all) => all.findIndex((x) => x.id === j.id) === i).sort((a, b) => b.id - a.id) : [];
  const [model, setModel] = useState<number | null>(null);
  const [threshold, setThreshold] = useState(0.6);
  const [all, setAll] = useState(false);
  const pick = model ?? models[0]?.id ?? null;
  const run = useMutation({
    mutationFn: async () => {
      const f = await pipelines.fromTemplate("recognize-actions", { pose_job: job, pose_node: node, action_job: pick, threshold, ...(all ? {} : { pose_sequence: seq }) });
      return pipelines.run({ spec: f.spec, job_name: `actions-${job}` });
    },
    onSuccess: () => { onQueued?.(); void qc.invalidateQueries({ queryKey: ["action-runs", job] }); void qc.invalidateQueries({ queryKey: ["jobs"] }); },
  });
  const close = () => { run.reset(); onClose(); }; // the next time it can queue again
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) close(); }} title={t("act.recognise")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        <p className="m-0 text-[13px] text-muted">{t("act.recognise_hint")}</p>
        <Field label={t("act.model")} htmlFor="act-model" hint={t("act.model_hint")}>
          <select id="act-model" value={pick ?? ""} onChange={(e) => setModel(Number(e.target.value) || null)} className={inputCls}>
            {!models.length && <option value="">{t("act.no_model")}</option>}
            {models.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}
          </select>
        </Field>
        <Field label={`${t("act.threshold")} ${Math.round(threshold * 100)}%`} htmlFor="act-threshold" hint={t("act.threshold_hint")}>
          <input id="act-threshold" type="range" min={0} max={0.95} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
        </Field>
        {several && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} />{t("act.all_videos")}</label>}
        {run.data && <p role="status" className="m-0 text-sm text-accent">{t("data.queued")} <Link to={`/experiments/${run.data.jobs[0].id}`}>#{run.data.jobs[0].id}</Link></p>}
        {run.error != null && <ErrorBox error={run.error} />}
        <div className="flex justify-end gap-2"><Button type="button" variant="ghost" onClick={close}>{t("common.close")}</Button>
          <Button type="submit" variant="primary" disabled={pick == null || run.isPending || run.isSuccess} data-testid="act-queue">{t("data.queue")}</Button></div>
      </form>
    </Modal>
  );
}

/** The recognised actions: the selected track's segment on this frame, all its segments, downloads and rules. */
export function ActionPanel({ runs, usable, run, results, error, track, frame, onRun, onChoose, onJump, labels }: {
  runs: ActionRun[]; usable: ActionRun[]; run?: ActionRun; results?: ActionResults; error: unknown; track: number | null; frame: number;
  onRun: () => void; onChoose: (id: number) => void; onJump: (f: number, track: number) => void; labels?: Label[];
}) {
  const { t } = useTranslation();
  const waiting = runs.filter((r) => UNFINISHED.includes(r.status) && !r.outputs.length); // the results are there just before the job ends
  const failed = runs[0]?.status === "failed" ? runs[0] : null;
  const row = results?.tracks.find((x) => x.track_id === track);
  const now = segmentAt(row?.segments, frame);
  const classes = results?.meta.classes ?? [];
  return (
    <Card title={t("act.title")} extra={<Button onClick={onRun} data-testid="act-recognise">{t("act.recognise")}</Button>}>
      <div className="flex flex-col gap-3 text-sm" data-testid="action-panel">
        {error != null && <ErrorBox error={error} />}
        {waiting.map((r) => <p key={r.id} role="status" className="m-0 flex items-center gap-2 text-xs"><Link to={`/experiments/${r.id}`}>#{r.id}</Link><StatusBadge status={r.status} /></p>)}
        {failed && <p role="alert" className="m-0 text-xs text-red">{t("act.run_failed")} <Link to={`/experiments/${failed.id}`}>#{failed.id}</Link></p>}
        {!run ? <p className="m-0 text-muted">{t("act.none")}</p> : (
          <>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              {usable.length > 1 ? (
                <select value={run.id} onChange={(e) => onChoose(Number(e.target.value))} aria-label={t("act.run")} className={clsx(compactCls, "h-8")}>
                  {usable.map((r) => <option key={r.id} value={r.id}>#{r.id} {r.name}</option>)}
                </select>
              ) : <Link to={`/tracking/${run.id}`}>#{run.id} {run.name}</Link>}
              {results && <span className="text-xs text-muted">{t("act.model")} {results.meta.model.job ? <Link to={`/experiments/${results.meta.model.job}`}>#{results.meta.model.job}</Link> : "—"} · ≥ {Math.round(results.meta.rules.threshold * 100)}%</span>}
              <ActionDownloads job={run.id} out={run.outputs[0]} />
            </div>
            {run.stale && <p role="status" className="m-0 rounded-lg bg-gold-soft px-3 py-2 text-xs text-gold">{t("act.stale")}</p>}
            {!results ? <Loading /> : track == null ? <p className="m-0 text-muted">{t("act.pick_track")}</p> : !row ? <p className="m-0 text-muted">{t("act.no_track", { track })}</p> : (
              <>
                <div className="rounded-lg bg-inner p-3" data-testid="action-now">
                  <div className="flex items-center gap-2"><span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: trackColor(track) }} /><b>#{track}</b><span className="num text-xs text-muted">{t("trk.frame")} {frame}</span></div>
                  {now ? (
                    <>
                      <div className="mt-1 text-lg font-bold" data-testid="action-name">{now.action ?? t("act.unknown")}{now.partner != null && <span className="ml-2 text-sm font-normal text-muted">{t("act.with", { id: now.partner })}</span>}{now.score != null && <span className="num ml-2 text-sm font-normal text-muted">{(now.score * 100).toFixed(1)}%</span>}</div>
                      <div className="num text-xs text-muted" data-testid="action-range">{t("act.frames", { a: now.start_frame, b: now.end_frame })} · {timeRange(now, row.fps)}</div>
                      {now.reason && <div className="text-xs text-gold">{t(reasonKey(now.reason))}{now.candidate && ` (${t("act.candidate", { name: now.candidate, score: Math.round((now.candidate_score ?? 0) * 100) })})`}</div>}
                    </>
                  ) : <div className="mt-1 text-muted">{t("act.outside", { a: row.first_frame, b: row.last_frame })}</div>}
                </div>
                <SegmentTable track={row} frame={frame} classes={classes} labels={labels} onPick={(f) => onJump(f, track)} />
              </>
            )}
          </>
        )}
      </div>
    </Card>
  );
}

export function ActionDownloads({ job, out }: { job: number; out: { file: string; csv: string; meta?: string } }) {
  const { t } = useTranslation();
  return (
    <span className="ml-auto flex gap-2 text-xs">
      <a href={api.fileUrl(job, `outputs/${out.csv}`)} download data-testid="act-csv">{t("act.csv")}</a>
      <a href={api.fileUrl(job, `outputs/${out.file}`)} download data-testid="act-jsonl">JSONL</a>
    </span>
  );
}

export function SegmentTable({ track, frame, classes, labels, onPick }: { track: ActionTrack; frame?: number; classes: string[]; labels?: Label[]; onPick: (f: number) => void }) {
  const { t } = useTranslation();
  return (
    <table className="w-full text-xs" data-testid="action-segments">
      <thead><tr className="text-left text-muted">{[t("act.class"), t("trk.frame"), t("act.time"), t("act.score")].map((h) => <th key={h} className="py-1 font-medium">{h}</th>)}</tr></thead>
      <tbody>{track.segments.map((s) => (
        <tr key={s.start_frame} onClick={() => onPick(s.start_frame)} className={clsx("cursor-pointer hover:bg-hover", frame != null && s.start_frame <= frame && frame <= s.end_frame && "bg-accent-soft")}>
          <td className="py-1"><span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: classColor(s.action, classes, labels) }} />{s.action ?? <span className="text-muted" title={t(reasonKey(s.reason))}>{t("act.unknown")}</span>}{s.partner != null && <span className="ml-1.5 text-muted">{t("act.with", { id: s.partner })}</span>}</td>
          <td className="num py-1">{s.start_frame}–{s.end_frame}</td><td className="num py-1">{timeRange(s, track.fps)}</td>
          <td className="num py-1">{s.score != null ? `${(s.score * 100).toFixed(1)}%` : "—"}</td>
        </tr>
      ))}</tbody>
    </table>
  );
}
