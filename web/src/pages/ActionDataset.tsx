// An action dataset: the labelled videos of pose-tracking jobs, which of them count as one recording, segments per
// class, what is missing for a good split, snapshots and training.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { PeopleCard } from "../components/PeoplePanel";
import { Button, Card, Empty, ErrorBox, Loading, PageHeader, Tag, compactCls } from "../components/ui";
import { trackingLink, type PoseSource } from "../lib/actions";
import { ann, type DatasetInfo, type Snapshot } from "../lib/annotate";
import { api, pipelines, type Job } from "../lib/api";
import { useLive } from "../lib/live";
import { ClassesDialog, JobsCard, SnapshotsCard, TrainDialog, trainsOn } from "./Dataset";

export function ActionDataset({ d }: { d: DatasetInfo }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const over = useQuery({ queryKey: ["ann", "actions", d.id], queryFn: () => ann.actions(d.id) });
  const poseJobs = useQuery({ queryKey: ["pose-jobs"], queryFn: pipelines.poseJobs });
  const jobs = useQuery({ queryKey: ["jobs", "dataset", d.id], queryFn: () => api.jobs({ limit: 100 }), refetchInterval: 15_000 });
  const live = useLive((s) => s.jobs);
  const mine = (jobs.data?.jobs ?? []).map((j) => ({ ...j, ...(live[j.id] ?? {}) }) as Job).filter((j) => trainsOn(j, d)).slice(0, 6);
  const [dialog, setDialog] = useState<"train" | "classes" | null>(null);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const refresh = () => qc.invalidateQueries({ queryKey: ["ann"] });
  const o = over.data;
  const add = useMutation({ mutationFn: (v: { job_id: number; node: string; sequences: string[] }) => ann.addSources(d.id, v), onSuccess: refresh });
  const [who, setWho] = useState("");
  const names = [...new Set((o?.sources ?? []).map((s) => s.assignee).filter(Boolean))].sort();
  const shown = (o?.sources ?? []).filter((s) => !names.includes(who) || s.assignee === who);
  const labelled = new Set((o?.sources ?? []).map((s) => `${s.job_id}/${s.sequence}`));
  const open = (poseJobs.data ?? []).flatMap((j) => j.sequences.filter((s) => !labelled.has(`${j.id}/${s.name}`)).map((s) => ({ job: j, seq: s })));
  /** Every video that is not in yet, job by job. */
  const addAll = async () => {
    for (const job of poseJobs.data ?? []) {
      const sequences = open.filter((x) => x.job.id === job.id).map((x) => x.seq.name);
      if (sequences.length) await add.mutateAsync({ job_id: job.id, node: job.node, sequences }).catch(() => {}); // shown above the list
    }
  };
  return (
    <>
      <Link to="/data" className="text-sm no-underline">← {t("data.title")}</Link>
      <PageHeader title={`${d.project.name} / ${d.name}`} subtitle={t("act.summary", { segments: o?.segments ?? 0, videos: o?.sources.length ?? 0, recordings: o?.recordings ?? 0 })}>
        <Button onClick={() => setDialog("classes")}>{t("data.edit_classes")}</Button>
        <Button variant="primary" onClick={() => setDialog("train")} disabled={!o?.segments}>{t("data.snapshot_train")}</Button>
      </PageHeader>
      {over.error && <ErrorBox error={over.error} />}
      {!o && !over.error && <Loading />}
      {o && (
        <div className="grid gap-5 xl:grid-cols-[1fr_340px]">
          <div className="flex min-w-0 flex-col gap-5">
            {o.warnings.length > 0 && (
              <Card title={t("trk.warnings")}>
                <ul className="m-0 flex flex-col gap-1 pl-5 text-sm text-gold" data-testid="act-warnings">{o.warnings.map((w, i) => <li key={i}>{t(`act.warn_${w.kind}`, { ...w, job: w.job, sequence: w.sequence })}</li>)}</ul>
              </Card>
            )}
            <Card title={t("act.sources")}>
              <p className="mt-0 mb-3 text-[13px] text-muted">{t("act.sources_hint")}</p>
              {names.length > 0 && (
                <select value={names.includes(who) ? who : ""} onChange={(e) => setWho(e.target.value)} aria-label={t("people.filter")} className={clsx(compactCls, "mb-3 h-8")}>
                  <option value="">{t("people.everyone")}</option>{names.map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              )}
              {!o.sources.length ? <Empty>{t("act.no_sources")}</Empty> : (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[640px] text-sm" data-testid="act-sources">
                    <thead><tr className="text-left text-xs text-muted">{[t("act.video"), t("act.pose_job"), t("act.n_segments"), t("act.recording"), t("act.group"), t("people.for_short"), t("act.finished"), ""].map((h, i) => <th key={i} className="px-1.5 py-1 font-medium">{h}</th>)}</tr></thead>
                    <tbody>{shown.map((s) => <SourceRow key={s.id} s={s} dataset={d.id} onChange={refresh} />)}</tbody>
                  </table>
                </div>
              )}
            </Card>
            <Card title={t("act.add_videos")}>
              <p className="mt-0 mb-3 text-[13px] text-muted">{t("act.add_videos_hint")}</p>
              {add.error && <ErrorBox error={add.error} />}
              {poseJobs.error ? <ErrorBox error={poseJobs.error} /> : !poseJobs.data ? <Loading /> : !open.length ? <Empty>{t(poseJobs.data.length ? "act.all_labelled" : "act.no_pose_jobs")} <Link to="/pipelines">{t("pipe.title")}</Link></Empty> : (
                <ul className="m-0 flex max-h-96 list-none flex-col gap-1 overflow-y-auto p-0 text-sm" data-testid="act-pose-jobs">
                  {open.map(({ job, seq }) => (
                    <li key={`${job.id}/${seq.name}`} className="flex items-center gap-3 rounded px-1.5 py-1 hover:bg-hover">
                      <span className="truncate">{seq.name}</span><span className="num text-xs text-muted">{t("data.n_frames", { count: seq.frames })} · {seq.fps} fps · #{job.id} {job.name}</span>
                      <button type="button" className="ml-auto shrink-0 text-accent hover:underline" disabled={add.isPending} aria-label={t("act.take_in_name", { name: seq.name })}
                        onClick={() => add.mutate({ job_id: job.id, node: job.node, sequences: [seq.name] })}>{t("act.take_in")}</button>
                      <Link className="shrink-0" to={trackingLink(job.id, { sequence: seq.name, dataset: d.id })}>{t("act.label")} →</Link>
                    </li>
                  ))}
                </ul>
              )}
              {open.length > 1 && <Button className="mt-3" disabled={add.isPending} onClick={() => void addAll()}>{t("act.take_all", { n: open.length })}</Button>}
            </Card>
          </div>
          <div className="flex min-w-0 flex-col gap-5">
            <Card title={t("act.per_class")}>
              <table className="w-full text-sm" data-testid="act-classes-table">
                <thead><tr className="text-left text-xs text-muted">{[t("act.class"), t("act.n_segments"), t("act.seconds"), t("act.recordings")].map((h, i) => <th key={h} className={clsx("py-1 font-medium", i && "text-right")}>{h}</th>)}</tr></thead>
                <tbody>{o.classes.map((c) => (
                  <tr key={c.label_id} className="border-t border-line"><td className="py-1.5"><span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: d.project.labels.find((l) => l.id === c.label_id)?.color }} />{c.name}</td>
                    <td className="num text-right">{c.segments}</td><td className="num text-right">{c.seconds.toFixed(1)}</td><td className="num text-right">{c.recordings}</td></tr>
                ))}</tbody>
              </table>
            </Card>
            <PeopleCard d={d} files={o.sources.length} />
            {mine.length > 0 && <JobsCard jobs={mine} />}
            <SnapshotsCard d={d} onTrain={(s) => { setSnapshot(s); setDialog("train"); }} />
          </div>
        </div>
      )}
      <TrainDialog open={dialog === "train"} onClose={() => { setDialog(null); setSnapshot(null); void refresh(); }} d={d} snapshot={snapshot} />
      <ClassesDialog open={dialog === "classes"} onClose={() => { setDialog(null); void refresh(); }} d={d} />
    </>
  );
}

/** One labelled video: its state, which recording it counts as, and a group text that joins copies of a video. */
function SourceRow({ s, dataset, onChange }: { s: PoseSource; dataset: number; onChange: () => void }) {
  const { t } = useTranslation();
  const [group, setGroup] = useState(s.group);
  const [asked, setAsked] = useState(false);
  const patch = useMutation({ mutationFn: (body: { group?: string; accept?: boolean; finished?: boolean }) => ann.patchSource(s.id, body), onSuccess: onChange });
  const remove = useMutation({ mutationFn: () => ann.deleteSource(s.id), onSuccess: onChange });
  const error = patch.error ?? remove.error;
  return (
    <>
      <tr className="border-t border-line">
        <td className="px-1.5 py-1.5"><Link to={trackingLink(s.job_id, { sequence: s.sequence, dataset })}>{s.sequence}</Link> {s.state !== "ok" && <Tag tone="gold">{t(`act.tag_${s.state}`)}</Tag>}</td>
        <td className="num px-1.5"><Link to={`/tracking/${s.job_id}`}>#{s.job_id}</Link></td>
        <td className="num px-1.5">{s.segments ?? 0}</td><td className="num px-1.5">{s.recording}</td>
        <td className="px-1.5"><input value={group} onChange={(e) => setGroup(e.target.value)} onBlur={() => { if (group.trim() !== s.group) patch.mutate({ group }); }} aria-label={t("act.group_of", { name: s.sequence })} placeholder="—" className={clsx(compactCls, "h-8 w-32")} /></td>
        <td className="max-w-28 truncate px-1.5" title={[s.labeled_by && t("people.by", { name: s.labeled_by }), s.reviewed_by && t("people.reviewer", { name: s.reviewed_by })].filter(Boolean).join(" · ") || undefined}>{s.assignee || "—"}</td>
        <td className="px-1.5"><input type="checkbox" checked={s.finished} disabled={patch.isPending} onChange={(e) => patch.mutate({ finished: e.target.checked })} aria-label={t("act.finished_name", { name: s.sequence })} /></td>
        <td className="px-1.5 text-right whitespace-nowrap">
          {s.state === "changed" && <button type="button" className="mr-3 text-xs text-accent" onClick={() => patch.mutate({ accept: true })}>{t("act.accept")}</button>}
          {asked ? <button type="button" className="text-xs text-red" onClick={() => remove.mutate()}>{t("act.remove_sure", { count: s.segments ?? 0 })}</button>
            : <button type="button" className="text-xs text-muted" onClick={() => setAsked(true)} aria-label={t("act.remove", { name: s.sequence })}>×</button>}
        </td>
      </tr>
      {error != null && <tr><td colSpan={8}><ErrorBox error={error} /></td></tr>}
    </>
  );
}
