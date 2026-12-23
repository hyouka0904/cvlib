import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { DetectionView } from "../components/DetectionView";
import { FirstSteps } from "../components/FirstSteps";
import { IconUpload } from "../components/icons";
import { NewJobDialog } from "../components/NewJobDialog";
import { MeasuredTag } from "../components/Benchmark";
import { Bar, Button, Card, Empty, ErrorBox, GROUP_TONE, Loading, PageHeader, StatusBadge, Tag, compactCls } from "../components/ui";
import { api, UNFINISHED, type Job, type LeaderRow } from "../lib/api";
import { ann } from "../lib/annotate";
import { eta, fmtBytes, fmtDuration, fmtParams } from "../lib/format";
import { useLive } from "../lib/live";
import { usePalette } from "../components/CommandPalette";

function useQueue() {
  return useQuery({ queryKey: ["jobs", "unfinished"], queryFn: () => api.jobs({ status: UNFINISHED, limit: 50 }), refetchInterval: 15000 });
}

function Activity({ jobs }: { jobs: Job[] }) {
  const { t } = useTranslation();
  const running = jobs.filter((j) => j.status === "running").length;
  const queued = jobs.filter((j) => j.status === "queued").length;
  return (
    <Link to="/experiments" className="flex h-11 items-center gap-2 rounded-[10px] bg-accent-soft px-3.5 text-sm text-accent">
      <span className="h-2 w-2 rounded-full bg-accent" />
      {running || queued ? t("overview.activity", { running, queued }) : t("overview.idle")}
    </Link>
  );
}

function QuickInference() {
  const { t } = useTranslation();
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  const [model, setModel] = useState("");
  const [conf, setConf] = useState(0.35);
  const [file, setFile] = useState<File | null>(null);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  const choices = board.data ?? [];
  const chosen: LeaderRow | undefined = choices.find((m) => m.name === model) ?? choices.find((m) => m.name === "D-FINE-S") ?? choices[0];
  const run = useMutation({ mutationFn: (f: File) => api.predict(f, chosen!.recipe_id, chosen!.weights, conf) });
  const pick = (f: File | undefined) => {
    if (!f || !chosen) return;
    setFile(f);
    run.mutate(f);
  };
  return (
    <Card title={<>{t("overview.quick")} <span className="ml-2 text-xs font-normal text-muted">{t("overview.quick_hint")}</span></>} className="flex flex-[2_1_560px] flex-col gap-3.5" tour="quick">
      {url && run.data ? (
        <div className="flex flex-col gap-2">
          <DetectionView src={url} width={run.data.width} height={run.data.height} detections={run.data.detections} />
          <div className="flex flex-wrap gap-3 text-xs text-muted">
            <span>{t("inf.detections", { n: run.data.detections.length })}</span>
            <span>{t("inf.time", { ms: run.data.time_ms, device: run.data.device })}</span>
            <button type="button" className="ml-auto text-accent" onClick={() => { setFile(null); run.reset(); }}>{t("common.close")}</button>
          </div>
        </div>
      ) : (
        <div
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
          className={`flex min-h-[132px] flex-col items-center justify-center gap-2.5 rounded-xl border-[1.5px] border-dashed p-4 text-center ${drag ? "border-accent bg-accent-soft" : "border-dash"}`}
        >
          <IconUpload size={28} className="text-accent" />
          <div className="text-[15px]">{run.isPending ? t("inf.running") : t("overview.drop")}</div>
          <input ref={input} type="file" accept="image/*" hidden onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
          <Button variant="primary" onClick={() => input.current?.click()} disabled={!chosen || run.isPending}>{t("overview.open_image")}</Button>
        </div>
      )}
      {run.error && <ErrorBox error={run.error} />}
      <div className="flex flex-wrap items-center gap-3 text-[13px] text-muted">
        <label htmlFor="qi-model">{t("overview.model")}</label>
        <select id="qi-model" className={compactCls} value={chosen?.name ?? ""} onChange={(e) => setModel(e.target.value)}>
          {choices.map((m) => <option key={m.name} value={m.name}>{m.name}</option>)}
        </select>
        <label htmlFor="qi-conf">{t("overview.conf", { value: conf.toFixed(2) })}</label>
        <input id="qi-conf" type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} className="w-32 accent-[var(--accent)]" />
      </div>
    </Card>
  );
}

function SystemCard() {
  const { t } = useTranslation();
  const sys = useQuery({ queryKey: ["system"], queryFn: api.system, refetchInterval: 30000 });
  const liveGpus = useLive((s) => s.gpus);
  const gpus = liveGpus ?? sys.data?.gpus ?? [];
  const disk = sys.data?.disk;
  return (
    <Card title={t("overview.system")} className="flex flex-[1_1_300px] flex-col gap-4">
      {sys.isLoading && <Loading />}
      {gpus.length === 0 && !sys.isLoading && <p className="m-0 text-[13px] text-muted">{t("overview.no_gpu")}</p>}
      {gpus.map((g) => (
        <div key={g.index} className="flex flex-col gap-3">
          <div>
            <div className="mb-1.5 flex justify-between text-[13px]"><span>{t("overview.gpu", { index: g.index, name: g.name })}</span><span className="num text-accent">{g.util != null ? `${g.util}%` : "—"}</span></div>
            <Bar value={(g.util ?? 0) / 100} />
          </div>
          {g.memory_total != null && (
            <div>
              <div className="mb-1.5 flex justify-between text-[13px]"><span>{t("overview.vram")}</span><span className="num">{g.memory_used != null ? `${(g.memory_used / 1024).toFixed(1)} / ` : ""}{(g.memory_total / 1024).toFixed(0)} GB</span></div>
              <Bar value={(g.memory_used ?? 0) / g.memory_total} color="blue" />
            </div>
          )}
        </div>
      ))}
      {disk && (
        <div>
          <div className="mb-1.5 flex justify-between text-[13px]"><span>{t("overview.disk")}</span><span className="num">{t("overview.disk_free", { free: fmtBytes(disk.free) })}</span></div>
          <Bar value={1 - disk.free / disk.total} color="gold" />
        </div>
      )}
    </Card>
  );
}

const RANK_STYLE = ["bg-gold-soft text-gold", "bg-accent-soft text-accent", "bg-accent-soft text-accent"];

export function Leaderboard({ rows, limit }: { rows: LeaderRow[]; limit?: number }) {
  const { t } = useTranslation();
  const max = Math.max(...rows.map((r) => r.published), 1);
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[560px] border-separate border-spacing-0 text-sm">
        <thead>
          <tr className="text-left text-xs tracking-wider text-muted">
            {["rank", "model_col", "map", "params", "speed", "verified"].map((k) => <th key={k} scope="col" className="border-b border-line px-2.5 py-3 font-medium">{t(`overview.${k}`)}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, limit).map((r, i) => (
            <tr key={r.name}>
              <td className="border-b border-line px-2.5 py-3"><span className={`num inline-flex h-[30px] w-[30px] items-center justify-center rounded-lg font-bold ${RANK_STYLE[i] ?? "bg-line text-muted"}`}>{i + 1}</span></td>
              <th scope="row" className="border-b border-line px-2.5 py-3 text-left font-medium"><div>{r.name}</div><div className="text-xs font-normal text-muted">{t(`family.${r.family}`)}</div></th>
              <td className="border-b border-line px-2.5 py-3">
                <div className="flex items-center gap-2.5"><div className="flex-1"><Bar value={r.published / max} color={i === 0 ? "gold" : r.family === "detr" ? "accent" : "blue"} /></div><span className="num w-9">{r.published.toFixed(1)}</span></div>
              </td>
              <td className="num border-b border-line px-2.5 py-3">{fmtParams(r.params)}</td>
              <td className="num border-b border-line px-2.5 py-3 text-muted">{r.speed?.latency_ms ? `${r.speed.latency_ms.toFixed(1)} ms` : "—"}</td>
              <td className="border-b border-line px-2.5 py-3">
                <MeasuredTag row={r} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function QueueCard({ jobs, onNew }: { jobs: Job[]; onNew: () => void }) {
  const { t } = useTranslation();
  const now = Date.now() / 1000;
  return (
    <Card title={t("overview.queue")} extra={<button type="button" className="text-accent" onClick={onNew}>{t("overview.new_exp")}</button>} className="flex flex-[1_1_300px] flex-col gap-3" tour="queue">
      {jobs.length === 0 && <Empty>{t("overview.empty_queue")}</Empty>}
      <div className="flex flex-col gap-3">
        {jobs.slice(0, 6).map((j) => {
          const p = j.latest?.progress;
          const left = eta(j.started_at, p, now);
          return (
            <Link key={j.id} to={`/experiments/${j.id}`} className="flex flex-col gap-2 rounded-[10px] border border-line bg-inner p-3 text-text hover:border-line2">
              <div className="flex items-center justify-between gap-2 text-sm"><span className="truncate">{j.name}</span><StatusBadge status={j.status} /></div>
              {p != null && j.status !== "queued" && (
                <>
                  <Bar value={p} height={6} />
                  <div className="flex justify-between text-xs text-muted"><span>{j.latest?.epoch != null ? t("overview.epoch", { epoch: j.latest.epoch }) : `${(p * 100).toFixed(0)}%`}</span>{left != null && <span>{t("overview.eta", { t: fmtDuration(left, t) })}</span>}</div>
                </>
              )}
            </Link>
          );
        })}
      </div>
    </Card>
  );
}

function ComponentsCard() {
  const { t } = useTranslation();
  const comps = useQuery({ queryKey: ["components"], queryFn: api.components });
  const picks = ["backbone", "neck", "head"].map((cat) => (comps.data ?? []).find((c) => c.category === cat)).filter(Boolean);
  return (
    <Card title={t("overview.components")} extra={<Link to="/components">{t("overview.all_components")}</Link>} className="flex flex-[1_1_300px] flex-col gap-3">
      <div className="flex flex-col gap-2">
        {picks.map((c) => (
          <div key={c!.name} className="flex items-center gap-3 rounded-[10px] border border-line bg-inner p-2.5">
            <Tag tone={GROUP_TONE[c!.category] ?? "muted"}>{t(`group.${c!.category}`, { defaultValue: c!.category })}</Tag>
            <span className="flex-1 truncate">{c!.name}</span>
            <span className="text-xs text-muted">{t("overview.ports", { in: c!.ports_in === "*" ? "N" : c!.ports_in, out: c!.ports_out })}</span>
          </div>
        ))}
        {comps.data && <div className="text-xs text-muted">{comps.data.length} · {["backbone", "neck", "head"].map((g) => `${t(`group.${g}`)} ${comps.data.filter((c) => c.category === g).length}`).join(" · ")}</div>}
      </div>
    </Card>
  );
}

/** The newest labelling projects; a project opens at its first dataset. */
export function ProjectsCard() {
  const { t } = useTranslation();
  const projects = useQuery({ queryKey: ["ann", "projects"], queryFn: ann.projects });
  const rows = [...(projects.data ?? [])].sort((a, b) => b.created_at - a.created_at);
  return (
    <Card title={t("overview.projects")} extra={<Link to="/data">{t("overview.all_projects")}</Link>} className="flex min-w-0 flex-[2_1_560px] flex-col gap-3">
      {projects.isLoading && <Loading />}
      {projects.error && <ErrorBox error={projects.error} onRetry={() => projects.refetch()} />}
      {projects.data && !rows.length && <Empty>{t("overview.projects_none")} <Link to="/data">{t("overview.projects_create")}</Link></Empty>}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {rows.slice(0, 6).map((p) => (
          <Link key={p.id} to={p.datasets?.[0] ? `/data/${p.datasets[0].id}` : "/data"} className="flex min-w-0 flex-col gap-2 rounded-[10px] border border-line bg-inner p-3 text-text hover:border-line2">
            <div className="flex items-center gap-2 text-sm"><span className="min-w-0 truncate font-medium">{p.name}</span><span className="ml-auto shrink-0"><Tag tone="accent">{t(`task.${p.task}`, { defaultValue: p.task })}</Tag></span></div>
            <div className="text-xs text-muted">{t("overview.project_info", { datasets: p.datasets?.length ?? 0, items: p.items ?? 0 })}</div>
          </Link>
        ))}
      </div>
    </Card>
  );
}

export function Overview() {
  const { t } = useTranslation();
  const queue = useQueue();
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  const openPalette = usePalette((s) => s.setOpen);
  const [newOpen, setNewOpen] = useState(false);
  const jobs = queue.data?.jobs ?? [];
  return (
    <>
      <PageHeader title={t("overview.title")} subtitle={t("overview.subtitle")}>
        <button type="button" onClick={() => openPalette(true)} className="flex h-11 min-w-60 items-center gap-2.5 rounded-[10px] border border-line2 bg-panel px-3.5 text-sm text-muted">
          {t("palette.placeholder")}
          <span className="num ml-auto rounded-md border border-line2 px-1.5 py-0.5 text-xs">Ctrl K</span>
        </button>
        <Activity jobs={jobs} />
      </PageHeader>
      <FirstSteps />
      <div className="flex flex-wrap gap-5">
        <QuickInference />
        <SystemCard />
      </div>
      <div className="flex flex-wrap gap-5">
        <Card title={t("overview.bench")} extra={<><span className="text-xs text-muted">{t("overview.bench_hint")}</span><Link to="/compare">{t("overview.full_table")}</Link></>} className="flex-[2_1_560px]" tour="bench">
          {board.isLoading ? <Loading /> : board.error ? <ErrorBox error={board.error} onRetry={() => board.refetch()} /> : <Leaderboard rows={(board.data ?? []).filter((r) => r.task === "detect")} limit={6} />}
        </Card>
        <QueueCard jobs={jobs} onNew={() => setNewOpen(true)} />
      </div>
      <div className="flex flex-wrap gap-5">
        <ProjectsCard />
        <ComponentsCard />
      </div>
      <NewJobDialog open={newOpen} onOpenChange={setNewOpen} />
    </>
  );
}
