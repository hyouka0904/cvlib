import { useInfiniteQuery, useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useParams } from "react-router-dom";

import { Browse } from "../components/Browse";
import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Modal } from "../components/Modal";
import { SkeletonEditor } from "../components/SkeletonEditor";
import { PeopleCard, usePeople } from "../components/PeoplePanel";
import { SplitCard, SplitFields } from "../components/SplitPanel";
import { VirtualGrid } from "../components/VirtualGrid";
import { ExploreDialog } from "../components/ExploreDialog";
import { Bar, Button, Card, Empty, ErrorBox, Field, Loading, PageHeader, StatusBadge, Tag, WarningList, compactCls, inputCls } from "../components/ui";
import { api, type Job, type Recipe } from "../lib/api";
import { about, ann, ITEM_STATUSES, oneClass, parseNames, queueOf, STATUS_TONE, type AttrDef, type ClassificationStats, type DatasetInfo, type Item, type ItemOrder, type KeypointStats, type GroupBy, type Readiness, type KptIssueKey, type Label, type SegmentationStats, type Snapshot, type SnapshotSplit, type TagDef } from "../lib/annotate";
import type { Skeleton } from "../lib/keypoints";
import { useLive } from "../lib/live";
import { annotator, NOBODY } from "../lib/people";
import { ActionDataset } from "./ActionDataset";

type Filter = "all" | ItemOrder | (typeof ITEM_STATUSES)[number];
type DialogName = "explore" | "add" | "import" | "export" | "prelabel" | "train" | "labels" | null;

/** Whether a training job read one of the dataset's snapshots. */
export const trainsOn = (j: Job, d?: DatasetInfo) =>
  j.kind === "train" && j.overrides.some((o) => o.includes("/snapshots/") && d?.snapshots.some((s) => o.includes(s.path.replace(/\\/g, "/"))));

export function Dataset() {
  const id = Number(useParams().id);
  const info = useQuery({ queryKey: ["ann", "dataset", id], queryFn: () => ann.dataset(id), staleTime: 0 }); // labelling changed it a moment ago
  if (info.isLoading) return <Loading />;
  if (info.error || !info.data) return <ErrorBox error={info.error} onRetry={() => info.refetch()} />;
  return info.data.project.task === "action" ? <ActionDataset d={info.data} /> : <MediaDataset key={id} id={id} />;
}

/** A dataset of images and videos. */
function MediaDataset({ id }: { id: number }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const info = useQuery({ queryKey: ["ann", "dataset", id], queryFn: () => ann.dataset(id), staleTime: 0 }); // labelling changed it a moment ago
  const [filter, setFilter] = useState<Filter>("all");
  const [q, setQ] = useState("");
  const [who, setWho] = useState("");
  const people = usePeople(id).data ?? [];
  const [dialog, setDialog] = useState<DialogName>(null);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);

  const status = (ITEM_STATUSES as string[]).includes(filter) ? filter : undefined;
  const order: ItemOrder = filter === "errors" || filter === "pending" || filter === "unsure" ? filter : "id";
  const items = useInfiniteQuery({
    queryKey: ["ann", "items", id, filter, q, who],
    queryFn: ({ pageParam }) => ann.items(id, { status, order, q: q || undefined, who: who || undefined, after: pageParam, limit: 300 }),
    initialPageParam: null as number | null,
    getNextPageParam: (last) => last.next,
  });
  const all = useMemo(() => items.data?.pages.flatMap((p) => p.items) ?? [], [items.data]);
  const refresh = () => qc.invalidateQueries({ queryKey: ["ann"] });

  // jobs started for this dataset: show progress, refresh the data when they finish
  const jobs = useQuery({ queryKey: ["jobs", "dataset", id], queryFn: () => api.jobs({ limit: 100 }), refetchInterval: 15_000 });
  const live = useLive((s) => s.jobs);
  const mine = useMemo(() => (jobs.data?.jobs ?? [])
    .map((j) => ({ ...j, ...(live[j.id] ?? {}) }) as Job)
    .filter((j) => (j.kind === "prelabel" && j.extra_args[j.extra_args.indexOf("--dataset") + 1] === String(id) && j.extra_args.includes("--dataset")) || trainsOn(j, info.data))
    .slice(0, 6), [jobs.data, live, id, info.data]);
  // jobs already done when the page opened need no refresh; one that finishes while it is open does
  const finished = useRef<Set<number> | null>(null);
  useEffect(() => {
    if (!jobs.data) return;
    const first = finished.current == null;
    const seen = (finished.current ??= new Set());
    let fresh = false;
    for (const j of mine) {
      if (j.status !== "done" || seen.has(j.id)) continue;
      seen.add(j.id);
      if (!first && j.kind === "prelabel") fresh = true;
    }
    if (fresh) void refresh();
  }, [mine, jobs.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const queue = queueOf({ status, order, who });
  const annotateFrom = (it?: Item) => {
    const target = it ?? all.find((x) => x.status === "unlabeled" || x.status === "in_progress") ?? all[0];
    if (target) navigate(`/annotate/${target.id}${queue ? `?${queue}` : ""}`);
  };

  const g = t("data.dataset");
  const open = (d: DialogName) => () => setDialog(d);
  const canExplore = info.data != null && info.data.items >= 2 && !["vos", "video", "action", "interaction"].includes(info.data.project.task);
  const commands: PaletteItem[] = [
    { id: "ds:add", group: g, label: t("data.add_images"), run: open("add") },
    { id: "ds:import", group: g, label: t("data.import"), run: open("import") },
    { id: "ds:export", group: g, label: t("data.export"), run: open("export") },
    ...(canExplore ? [{ id: "ds:explore", group: g, label: t("ex.open"), run: open("explore") }] : []),
    { id: "ds:prelabel", group: g, label: t("data.prelabel"), run: open("prelabel") },
    { id: "ds:train", group: g, label: t("data.snapshot_train"), run: open("train") },
    { id: "ds:labels", group: g, label: t("data.edit_labels"), run: open("labels") },
    { id: "ds:accept", group: g, label: t("data.accept_all"), run: () => ann.pending(id, true).then(refresh) },
    { id: "ds:reject", group: g, label: t("data.reject_all"), run: () => ann.pending(id, false).then(refresh) },
  ];
  usePageCommands("dataset", commands);

  if (info.isLoading) return <Loading />;
  if (info.error || !info.data) return <ErrorBox error={info.error} onRetry={() => info.refetch()} />;
  const d = info.data;
  const done = d.status_counts.done + d.status_counts.reviewed;

  return (
    <>
      <Link to="/data" className="text-sm no-underline">← {t("data.title")}</Link>
      <PageHeader title={`${d.project.name} / ${d.name}`} subtitle={t(d.videos || d.project.task === "video" ? "data.summary_files" : "data.summary", { items: d.items, done, pending: d.pending })}>
        <Button onClick={() => setDialog("add")}>{t("data.add_images")}</Button>
        {!["vos", "video", "action", "interaction"].includes(d.project.task) && <Button onClick={() => setDialog("explore")} disabled={!canExplore}>{t("ex.open")}</Button>}
        <Button onClick={() => setDialog("prelabel")} disabled={!d.items}>{t("data.prelabel")}</Button>
        <Button onClick={() => setDialog("train")} disabled={!done && d.project.task !== "semantic_seg"}>{t("data.snapshot_train")}</Button>
        <Button variant="primary" onClick={() => annotateFrom()} disabled={!all.length}>{t("data.annotate")}</Button>
      </PageHeader>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[13px]">
        {(d.project.task === "vos" ? (["import", "export"] as const) : (["import", "export", "labels"] as const)).map((k) => (
          <button key={k} type="button" className="text-accent hover:underline" onClick={() => setDialog(k)}>{t(k === "labels" ? (d.project.task === "detect" || d.project.task === "rotated" || d.project.task === "ocr" || !d.project.task ? "data.edit_labels" : d.project.task === "anomaly" ? "data.edit_defects" : d.project.task === "keypoint" ? "data.edit_skeleton" : "data.edit_classes") : `data.${k}`)}</button>
        ))}
        <span className="text-muted">{t("data.more_in_palette")}</span>
      </div>

      <div className="grid gap-5 xl:grid-cols-[1fr_340px]">
        <Card>
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <div role="radiogroup" aria-label={t("data.filter")} className="flex flex-wrap gap-1">
              {(["all", ...ITEM_STATUSES, "pending", "unsure", "errors"] as Filter[]).map((f) => (
                <button key={f} type="button" role="radio" aria-checked={filter === f} title={f === "unsure" ? t("data.unsure_hint") : undefined} onClick={() => setFilter(f)}
                  className={clsx("h-8 rounded-lg px-3 text-[13px]", filter === f ? "bg-hover text-text" : "text-muted hover:text-text")}>
                  {t(`data.f_${f}`)}{f === "pending" && d.pending ? ` ${d.pending}` : ""}{f === "errors" && d.errors ? ` ${d.errors}` : ""}
                </button>
              ))}
            </div>
            {people.some((p) => p.name && p.assigned) && (
              <select value={who} onChange={(e) => setWho(e.target.value)} aria-label={t("people.filter")} className={clsx(compactCls, "ml-auto max-w-40")}>
                <option value="">{t("people.everyone")}</option>
                {people.filter((p) => p.assigned).map((p) => <option key={p.name} value={p.name || NOBODY}>{p.name ? (p.name === annotator() ? t("people.mine", { name: p.name }) : p.name) : t("people.nobody")}</option>)}
              </select>
            )}
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder={t("data.search")} aria-label={t("data.search")} className={clsx(compactCls, "w-44", !people.some((p) => p.name && p.assigned) && "ml-auto")} />
          </div>
          {items.isLoading && <Loading />}
          {items.error && <ErrorBox error={items.error} />}
          {items.data && !all.length && (
            <Empty>
              {d.items ? t(filter === "unsure" && !q ? "data.no_unsure" : "data.no_match") : <><div className="mb-3 text-text">{t("data.no_items", about(d.project.task))}</div><Button variant="primary" onClick={() => setDialog("add")}>{t("data.add_images")}</Button></>}
            </Empty>
          )}
          {all.length > 0 && (
            <VirtualGrid
              items={all}
              height="calc(100vh - 300px)"
              label={t("data.items")}
              onEnd={() => { if (items.hasNextPage && !items.isFetchingNextPage) void items.fetchNextPage(); }}
              render={(it) => <Thumb item={it} onOpen={() => annotateFrom(it)} classes={oneClass(d.project.task) ? d.project.tags : undefined} seg={d.project.task === "semantic_seg" || d.project.task === "panoptic"} normal={d.project.task === "anomaly"} doubt={filter === "unsure"} />}
            />
          )}
        </Card>
        <div className="flex min-w-0 flex-col gap-5">
          <ProgressCard d={d} />
          {mine.length > 0 && <JobsCard jobs={mine} />}
          {oneClass(d.project.task) ? <ClassReadinessCard id={id} d={d} /> : d.project.task === "semantic_seg" ? <SegReadinessCard id={id} d={d} /> : d.project.task === "keypoint" ? <KptReadinessCard id={id} d={d} /> : READY_TASKS.includes(d.project.task) ? <ReadinessCard id={id} d={d} /> : <StatsCard id={id} items={d.items} />}
          {!["semantic_seg", "panoptic", "vos"].includes(d.project.task) && <ChecksCard id={id} />}
          {d.items > 0 && d.project.task !== "anomaly" && <SplitCard id={id} />}
          {d.items > 0 && <PeopleCard d={d} />}
          <SnapshotsCard d={d} onTrain={(s) => { setSnapshot(s); setDialog("train"); }} />
        </div>
      </div>

      <AddImagesDialog open={dialog === "add"} onClose={() => { setDialog(null); refresh(); }} id={id} task={d.project.task} />
      <ImportDialog open={dialog === "import"} onClose={() => { setDialog(null); refresh(); }} id={id} task={d.project.task} />
      <ExportDialog open={dialog === "export"} onClose={() => setDialog(null)} id={id} task={d.project.task} />
      {dialog === "explore" && <ExploreDialog source={{ dataset: id }} name={d.name} onClose={() => setDialog(null)} />}
      <PrelabelDialog open={dialog === "prelabel"} onClose={() => setDialog(null)} d={d} />
      <TrainDialog open={dialog === "train"} onClose={() => { setDialog(null); setSnapshot(null); refresh(); }} d={d} snapshot={snapshot} />
      <LabelsDialog open={dialog === "labels"} onClose={() => { setDialog(null); refresh(); }} d={d} />
    </>
  );
}

function Thumb({ item, onOpen, classes, seg = false, normal = false, doubt = false }: { item: Item; onOpen: () => void; classes?: TagDef[]; seg?: boolean; normal?: boolean; doubt?: boolean }) {
  const { t } = useTranslation();
  const name = (id: number) => classes?.find((c) => c.id === id)?.name ?? `#${id}`;
  const known = (id: number) => !classes || classes.some((c) => c.id === id); // a removed class no longer counts
  const accepted = (item.tags?.accepted ?? []).filter(known), pending = (item.tags?.pending ?? []).filter(known);
  return (
    <button type="button" onClick={onOpen} title={[item.name, item.assignee && t("people.for", { name: item.assignee }), item.labeled_by && t("people.by", { name: item.labeled_by }), item.reviewed_by && t("people.reviewer", { name: item.reviewed_by })].filter(Boolean).join("\n")} className="group relative h-full w-full overflow-hidden rounded-lg border border-line bg-inner p-0 text-left">
      <img src={ann.imageUrl(item.id, 256)} alt={item.name} loading="lazy" className="h-full w-full object-cover opacity-90 group-hover:opacity-100" />
      {seg && item.n_ann > 0 && <img src={`${ann.maskPngUrl(item.id, "label", true)}&v=${item.updated_at}`} alt="" loading="lazy" className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-45 [image-rendering:pixelated]" data-testid="thumb-mask" />}
      {item.kind === "video" && <span className="absolute left-1.5 top-1.5 rounded bg-black/70 px-1.5 text-[11px] text-white">▶ {t("data.n_frames", { count: item.frames })}</span>}
      {item.split && <span className="absolute right-1.5 top-1.5 rounded bg-black/70 px-1.5 text-[11px] text-white">{t(`split.short_${item.split}`)}</span>}
      <div className="absolute inset-x-0 bottom-0 flex items-center gap-1 bg-gradient-to-t from-black/80 to-transparent px-1.5 pt-4 pb-1 text-[11px] text-white">
        <span className="truncate">{item.name.split("/").pop()}</span>
        <span className="ml-auto flex gap-1">
          {!classes && item.n_pending > 0 && <Tag tone="blue">{item.n_pending}?</Tag>}
          {doubt && item.doubt != null && <Tag tone="gold">{t("data.doubt", { n: Math.round(item.doubt * 100) })}</Tag>}
          {item.fp + item.fn > 0 && <Tag tone="red">{t("data.err", { fp: item.fp, fn: item.fn })}</Tag>}
          {classes ? (
            <>
              {!!item.tags?.segments && <Tag tone="muted">{t("cuts.n", { n: item.tags.segments })}</Tag>}
              {accepted.map((c, i) => <Tag key={i} tone={accepted.length > 1 && !item.tags?.segments ? "red" : "accent"}>{name(c)}</Tag>)}
              {!accepted.length && pending.map((c, i) => <Tag key={i} tone="blue">{name(c)}?</Tag>)}
              {item.status !== "done" && <Tag tone={STATUS_TONE[item.status]}>{t(`data.s_${item.status}`)}</Tag>}
            </>
          ) : <Tag tone={STATUS_TONE[item.status]}>{item.status === "done" && !item.n_ann ? t(seg ? "data.seg_all_ignore" : normal ? "data.normal" : "data.negative") : t(`data.s_${item.status}`)}</Tag>}
        </span>
      </div>
    </button>
  );
}

function ProgressCard({ d }: { d: DatasetInfo }) {
  const { t } = useTranslation();
  const total = Math.max(d.items, 1);
  const colors = { unlabeled: "bg-line2", in_progress: "bg-blue", done: "bg-accent", reviewed: "bg-gold" } as const;
  return (
    <Card title={t("data.progress")}>
      <div className="mb-3 flex h-2.5 overflow-hidden rounded bg-line" role="img" aria-label={t("data.progress")}>
        {ITEM_STATUSES.map((s) => <div key={s} className={colors[s]} style={{ width: `${(d.status_counts[s] / total) * 100}%` }} />)}
      </div>
      <dl className="m-0 grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
        {ITEM_STATUSES.map((s) => (
          <div key={s} className="flex items-center gap-2">
            <span className={clsx("h-2 w-2 rounded-full", colors[s])} />
            <dt className="text-muted">{t(`data.s_${s}`)}</dt>
            <dd className="num m-0 ml-auto">{d.status_counts[s]}</dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}

/** The newest snapshots with their training / validation sizes (images, or segments of an action dataset). */
export function SnapshotsCard({ d, onTrain }: { d: DatasetInfo; onTrain: (s: Snapshot) => void }) {
  const { t } = useTranslation();
  if (!d.snapshots.length) return null;
  const size = (s?: SnapshotSplit) => s?.segments ?? s?.texts ?? s?.videos ?? s?.images ?? 0;
  return (
    <Card title={t("data.snapshots")}>
      <ul className="m-0 flex list-none flex-col gap-2 p-0 text-sm">
        {d.snapshots.slice(0, 5).map((s) => (
          <li key={s.id} className="flex items-center gap-2">
            <span className="truncate">{s.name}{s.counts.datasets ? ` (${t("data.n_datasets", { n: s.counts.datasets.length })})` : ""}</span>
            <span className="text-xs text-muted" title={t(d.project.task === "action" ? "act.train_val" : "data.train_val", { train: s.counts.train?.recordings, val: s.counts.val?.recordings })}>{size(s.counts.train)}/{size(s.counts.val)}{s.counts.test ? `/${size(s.counts.test)}` : ""}</span>
            <button type="button" className="ml-auto text-[13px] text-accent hover:underline" onClick={() => onTrain(s)}>{t("data.train")}</button>
          </li>
        ))}
      </ul>
    </Card>
  );
}

export function JobsCard({ jobs }: { jobs: Job[] }) {
  const { t } = useTranslation();
  return (
    <Card title={t("data.jobs")}>
      <ul className="m-0 flex list-none flex-col gap-2.5 p-0 text-sm">
        {jobs.map((j) => (
          <li key={j.id}>
            <div className="flex items-center gap-2">
              <Link to={`/experiments/${j.id}`} className="truncate no-underline">#{j.id} {j.name}</Link>
              <span className="ml-auto"><StatusBadge status={j.status} /></span>
            </div>
            {j.status === "running" && j.latest?.progress != null && <div className="mt-1.5"><Bar value={j.latest.progress} /></div>}
          </li>
        ))}
      </ul>
    </Card>
  );
}

function StatsCard({ id, items }: { id: number; items: number }) {
  const { t } = useTranslation();
  const stats = useQuery({ queryKey: ["ann", "stats", id, items], queryFn: () => ann.stats(id), staleTime: 0 });
  const s = stats.data;
  if (!s) return null;
  const max = Math.max(1, ...s.labels.map((l) => l.count));
  return (
    <Card title={t("data.stats")} extra={<span className="text-muted">{t("data.n_boxes", { count: s.boxes })}</span>}>
      {s.imbalance && <p role="status" className="mt-0 mb-3 rounded-lg bg-gold-soft px-3 py-2 text-[13px] text-gold">{t("data.imbalance", s.imbalance)}</p>}
      <ul className="m-0 flex list-none flex-col gap-2 p-0 text-sm">
        {s.labels.map((l) => (
          <li key={l.label_id}>
            <div className="mb-1 flex"><span>{l.name}</span><span className="num ml-auto text-muted">{l.count}</span></div>
            <Bar value={l.count / max} height={6} />
          </li>
        ))}
      </ul>
      {s.boxes > 0 && (
        <div className="mt-4 text-[13px] text-muted">
          {t("data.sizes")}: {(["small", "medium", "large"] as const).map((k) => `${t(`data.${k}`)} ${s.sizes[k]}`).join(" · ")}
        </div>
      )}
      {s.tags.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5">{s.tags.map((tg) => <Tag key={tg.label_id}>{tg.name} {tg.count}</Tag>)}</div>
      )}
    </Card>
  );
}

export const READINESS_KEYS = ["unlabeled", "pending", "not_done", "multiple", "videos"] as const;

/** Classification readiness: how many images a snapshot will use, which are left out and why. */
export function ClassReadiness({ c, task, compact = false }: { c: ClassificationStats; task?: string; compact?: boolean }) {
  const { t } = useTranslation();
  const max = Math.max(1, ...c.per_class.map((x) => x.count));
  return (
    <div className="flex flex-col gap-3" data-testid="class-readiness">
      <p className="m-0 text-sm">
        <span className="num text-lg font-bold text-accent">{c.counts.labeled}</span>{" "}
        {t("data.ready_used", { total: c.counts.total, ...about(task) })}
        {!!c.counts.segments && <span className="block text-xs text-muted">{t("cuts.ready", { n: c.counts.segments })}</span>}
      </p>
      <ul className="m-0 flex list-none flex-col gap-1 p-0 text-[13px]">
        {READINESS_KEYS.filter((k) => c.counts[k] > 0).map((k) => (
          <li key={k} className="flex gap-2" data-testid={`ready-${k}`}>
            <span className="num w-8 shrink-0 text-right font-semibold text-gold">{c.counts[k]}</span>
            <span className="text-muted">{t(`data.ready_${k}`)}</span>
            {!compact && c.examples[k]?.[0] != null && (
              <Link to={`/annotate/${c.examples[k][0]}`} className="ml-auto shrink-0 no-underline">{t("data.open")} →</Link>
            )}
          </li>
        ))}
      </ul>
      {!compact && (
        <ul className="m-0 flex list-none flex-col gap-2 p-0 text-sm">
          {c.per_class.map((x) => (
            <li key={x.label_id}>
              <div className="mb-1 flex"><span>{x.name}</span><span className="num ml-auto text-muted">{x.count}</span></div>
              <Bar value={x.count / max} height={6} />
            </li>
          ))}
        </ul>
      )}
      {c.empty_classes.length > 0 && (
        <p role="status" className="m-0 rounded-lg bg-gold-soft px-3 py-2 text-[13px] text-gold">{t("data.empty_classes", { names: c.empty_classes.join(", "), ...about(task) })}</p>
      )}
    </div>
  );
}

function ClassReadinessCard({ id, d }: { id: number; d: DatasetInfo }) {
  const { t } = useTranslation();
  const stats = useQuery({ queryKey: ["ann", "stats", id, d.items, d.pending, d.status_counts], queryFn: () => ann.stats(id), staleTime: 0 });
  const c = stats.data?.classification;
  return (
    <Card title={t("data.readiness")}>
      {!c ? <Loading /> : <ClassReadiness c={c} task={d.project.task} />}
      <p className="mt-3 mb-0 text-xs text-muted">{t("data.ready_rule")}</p>
    </Card>
  );
}

export const SEG_READINESS_KEYS = ["partial", "all_ignore", "unlabeled", "invalid", "pending", "videos"] as const;

/** Semantic segmentation readiness: images a snapshot trains on, the ones left out and why, pixels per class. */
export function SegReadiness({ c, compact = false }: { c: SegmentationStats; compact?: boolean }) {
  const { t } = useTranslation();
  const max = Math.max(1, ...c.per_class.map((x) => x.pixels));
  const share = c.pixels ? c.labelled_pixels / c.pixels : 0;
  return (
    <div className="flex flex-col gap-3" data-testid="seg-readiness">
      <p className="m-0 text-sm">
        <span className="num text-lg font-bold text-accent" data-testid="seg-valid">{c.counts.valid}</span>{" "}
        {t("data.seg_ready_used", { total: c.counts.total })}
        {c.pixels > 0 && <span className="block text-xs text-muted">{t("data.seg_labelled_share", { pct: (share * 100).toFixed(1) })}</span>}
      </p>
      <ul className="m-0 flex list-none flex-col gap-1 p-0 text-[13px]">
        {SEG_READINESS_KEYS.filter((k) => c.counts[k] > 0).map((k) => (
          <li key={k} className="flex gap-2" data-testid={`seg-ready-${k}`}>
            <span className={clsx("num w-8 shrink-0 text-right font-semibold", k === "invalid" ? "text-red" : "text-gold")}>{c.counts[k]}</span>
            <span className="text-muted">{t(`data.seg_ready_${k}`, { values: c.invalid_values.join(", ") })}</span>
            {!compact && c.examples[k]?.[0] != null && (
              <Link to={`/annotate/${c.examples[k]![0]}`} className="ml-auto shrink-0 no-underline">{t("data.open")} →</Link>
            )}
          </li>
        ))}
      </ul>
      {!compact && (
        <ul className="m-0 flex list-none flex-col gap-2 p-0 text-sm">
          {c.per_class.map((x) => (
            <li key={x.label_id}>
              <div className="mb-1 flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: x.color }} /><span>{x.name}</span><span className="num ml-auto text-muted">{x.pixels.toLocaleString()}</span></div>
              <Bar value={x.pixels / max} height={6} />
            </li>
          ))}
        </ul>
      )}
      {c.empty_classes.length > 0 && (
        <p role="status" className="m-0 rounded-lg bg-gold-soft px-3 py-2 text-[13px] text-gold">{t("data.seg_empty_classes", { names: c.empty_classes.join(", ") })}</p>
      )}
    </div>
  );
}

function SegReadinessCard({ id, d }: { id: number; d: DatasetInfo }) {
  const { t } = useTranslation();
  const stats = useQuery({ queryKey: ["ann", "stats", id, d.items, d.pending, d.status_counts], queryFn: () => ann.stats(id), staleTime: 0 });
  const c = stats.data?.segmentation;
  return (
    <Card title={t("data.readiness")}>
      {!c ? <Loading /> : <SegReadiness c={c} />}
      <p className="mt-3 mb-0 text-xs text-muted">{t("data.seg_ready_rule")}</p>
    </Card>
  );
}

const KPT_ISSUES: KptIssueKey[] = ["no_box", "no_keypoints", "pending_only", "wrong_length", "other_label"];

/** Keypoint readiness: instances a snapshot trains on, the ones left out and why, labelled points per keypoint. */
export function KptReadiness({ c, compact = false }: { c: KeypointStats; compact?: boolean }) {
  const { t } = useTranslation();
  const rows: { key: string; n: number; example?: number; tone: string }[] = [
    ...KPT_ISSUES.map((k) => ({ key: k, n: c.instances[k], example: c.examples[k]?.[0], tone: k === "wrong_length" || k === "other_label" ? "text-red" : "text-gold" })),
    { key: "not_done", n: c.items.not_done, example: c.examples.not_done?.[0], tone: "text-gold" },
    { key: "videos", n: c.items.videos, example: c.examples.videos?.[0], tone: "text-muted" },
    { key: "pending_points", n: c.instances.pending_points, tone: "text-blue" },
  ];
  return (
    <div className="flex flex-col gap-3" data-testid="kpt-readiness">
      <p className="m-0 text-sm">
        <span className="num text-lg font-bold text-accent" data-testid="kpt-usable">{c.instances.usable}</span>{" "}
        {t("data.kpt_ready_used", { total: c.instances.total, images: c.items.done })}
      </p>
      <ul className="m-0 flex list-none flex-col gap-1 p-0 text-[13px]">
        {rows.filter((r) => r.n > 0).map((r) => (
          <li key={r.key} className="flex gap-2" data-testid={`kpt-ready-${r.key}`}>
            <span className={clsx("num w-8 shrink-0 text-right font-semibold", r.tone)}>{r.n}</span>
            <span className="text-muted">{t(`data.kpt_ready_${r.key}`)} <span className="text-xs">— {t(`data.kpt_left_${r.key}`)}</span></span>
            {!compact && r.example != null && <Link to={`/annotate/${r.example}`} className="ml-auto shrink-0 no-underline">{t("data.open")} →</Link>}
          </li>
        ))}
      </ul>
      {!compact && (
        <table className="w-full text-xs" data-testid="kpt-per-keypoint">
          <thead><tr className="text-muted"><th className="text-left font-normal">{t("data.kpt_point")}</th><th className="text-right font-normal">{t("data.kpt_visible")}</th><th className="text-right font-normal">{t("data.kpt_occluded")}</th><th className="text-right font-normal">{t("data.kpt_unlabelled")}</th></tr></thead>
          <tbody>
            {c.per_keypoint.map((p) => (
              <tr key={p.index}><td>{p.index + 1}. {p.name}</td><td className="num text-right">{p.visible}</td><td className="num text-right">{p.occluded}</td><td className="num text-right text-muted">{p.unlabelled}</td></tr>
            ))}
          </tbody>
        </table>
      )}
      {c.empty_keypoints.length > 0 && (
        <p role="status" className="m-0 rounded-lg bg-gold-soft px-3 py-2 text-[13px] text-gold">{t("data.kpt_empty_points", { names: c.empty_keypoints.join(", ") })}</p>
      )}
    </div>
  );
}

function KptReadinessCard({ id, d }: { id: number; d: DatasetInfo }) {
  const { t } = useTranslation();
  const stats = useQuery({ queryKey: ["ann", "stats", id, d.items, d.pending, d.status_counts], queryFn: () => ann.stats(id), staleTime: 0 });
  const c = stats.data?.keypoints;
  return (
    <Card title={t("data.readiness")}>
      {stats.error ? <ErrorBox error={stats.error} /> : !c ? <Loading /> : <KptReadiness c={c} />}
      <p className="mt-3 mb-0 text-xs text-muted">{t("data.kpt_ready_rule")}</p>
    </Card>
  );
}

/** Projects whose readiness the server reports in one form. */
const READY_TASKS = ["ocr", "anomaly", "panoptic", "vos"];

/** What a snapshot of a text, anomaly, panoptic or video object dataset uses, and what is left out and why. */
export function ReadinessList({ c, task, compact = false }: { c: Readiness; task: string; compact?: boolean }) {
  const { t } = useTranslation();
  const max = Math.max(1, ...c.classes.map((x) => x.count));
  return (
    <div className="flex flex-col gap-3" data-testid="readiness">
      <p className="m-0 text-sm"><span className="num text-lg font-bold text-accent" data-testid="ready-used">{c.used}</span> {t(`data.r_used_${c.unit}`, { total: c.total })}</p>
      <ul className="m-0 flex list-none flex-col gap-1 p-0 text-[13px]">
        {c.rows.filter((r) => r.count > 0).map((r) => (
          <li key={r.key} className="flex gap-2" data-testid={`ready-${r.key}`}>
            <span className="num w-8 shrink-0 text-right font-semibold text-gold">{r.count}</span>
            <span className="text-muted">{t(`data.r_${task}_${r.key}`)}</span>
            {!compact && r.example != null && <Link to={`/annotate/${r.example}`} className="ml-auto shrink-0 no-underline">{t("data.open")} →</Link>}
          </li>
        ))}
      </ul>
      {(c.warnings ?? []).map((w) => <p key={w} role="status" className="m-0 rounded-lg bg-gold-soft px-3 py-2 text-[13px] text-gold">{t(`data.r_${task}_${w}`)}</p>)}
      {!compact && c.classes.length > 0 && (
        <ul className="m-0 flex list-none flex-col gap-2 p-0 text-sm">
          {c.classes.map((x) => (
            <li key={x.name}>
              <div className="mb-1 flex items-center gap-1.5">{x.color && <span className="h-2.5 w-2.5 rounded-sm" style={{ background: x.color }} />}<span>{x.name === "good" && task === "anomaly" ? t("annotate.good") : x.name}</span><span className="num ml-auto text-muted">{x.count}</span></div>
              <Bar value={x.count / max} height={6} />
            </li>
          ))}
        </ul>
      )}
      {!compact && c.characters && <p className="m-0 text-[13px] break-all text-muted">{t("data.r_characters", { count: [...c.characters].length })}: <span className="font-mono text-text">{c.characters}</span></p>}
    </div>
  );
}

function ReadinessCard({ id, d }: { id: number; d: DatasetInfo }) {
  const { t } = useTranslation();
  const stats = useQuery({ queryKey: ["ann", "stats", id, d.items, d.pending, d.status_counts], queryFn: () => ann.stats(id), staleTime: 0 });
  const c = stats.data?.readiness;
  return (
    <Card title={t("data.readiness")}>
      {stats.error ? <ErrorBox error={stats.error} /> : !c ? <Loading /> : <ReadinessList c={c} task={d.project.task} />}
      <p className="mt-3 mb-0 text-xs text-muted">{t(`data.r_${d.project.task}_rule`)}</p>
    </Card>
  );
}

function ChecksCard({ id }: { id: number }) {
  const { t } = useTranslation();
  const checks = useMutation({ mutationFn: () => ann.checks(id) });
  const c = checks.data;
  return (
    <Card title={t("data.checks")} extra={<button type="button" className="text-accent hover:underline" onClick={() => checks.mutate()} disabled={checks.isPending}>{checks.isPending ? t("common.loading") : t("data.run_checks")}</button>}>
      {!c && <p className="m-0 text-[13px] text-muted">{t("data.checks_hint")}</p>}
      {c && !c.issues.length && <p className="m-0 text-sm text-accent">{t("data.no_issues")}</p>}
      {c && c.issues.length > 0 && (
        <>
          <div className="mb-2 flex flex-wrap gap-1.5">{Object.entries(c.totals).map(([k, n]) => <Tag key={k} tone="red">{t(`data.issue_${k}`)} {n}</Tag>)}</div>
          <ul className="m-0 max-h-60 list-none overflow-y-auto p-0 text-[13px]">
            {c.issues.slice(0, 100).map((i, n) => (
              <li key={n}><Link to={`/annotate/${i.item_id}`} className="flex gap-2 py-1 no-underline"><span className="truncate text-text">{i.item}</span><span className="ml-auto shrink-0 text-muted">{t(`data.issue_${i.kind}`)}</span></Link></li>
            ))}
          </ul>
        </>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------------- dialogs
function AddImagesDialog({ open, onClose, id, task }: { open: boolean; onClose: () => void; id: number; task: string }) {
  const { t } = useTranslation();
  const classify = oneClass(task);
  const [folder, setFolder] = useState("");
  const [sorted, setSorted] = useState(false); // one folder per class
  const input = useRef<HTMLInputElement>(null);
  const upload = useMutation({ mutationFn: (files: File[]) => ann.upload(id, files) });
  const fromFolder = useMutation({ mutationFn: () => ann.importFolder(id, folder.trim(), classify && sorted) });
  const res = upload.data ?? fromFolder.data;
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { upload.reset(); fromFolder.reset(); onClose(); } }} title={t("data.add_images")}>
      <div className="flex flex-col gap-5">
        <div>
          <h3 className="mt-0 mb-2 text-sm font-bold">{t("data.from_browser")}</h3>
          <input ref={input} type="file" accept="image/*,video/*,.mp4,.avi,.mov,.mkv,.webm" multiple hidden onChange={(e) => { const f = [...(e.target.files ?? [])]; e.target.value = ""; if (f.length) { fromFolder.reset(); upload.mutate(f); } }} />
          <Button variant="primary" onClick={() => input.current?.click()} disabled={upload.isPending}>{upload.isPending ? t("inf.uploading") : t("data.choose_files", about(task))}</Button>
          <p className="mb-0 text-xs text-muted">{t("data.from_browser_hint")}</p>
        </div>
        <form onSubmit={(e) => { e.preventDefault(); if (folder.trim()) { upload.reset(); fromFolder.mutate(); } }}>
          <h3 className="mt-0 mb-2 text-sm font-bold">{t("data.from_server")}</h3>
          <div className="flex gap-2">
            <input value={folder} onChange={(e) => setFolder(e.target.value)} placeholder="/data/images" aria-label={t("data.folder")} className={inputCls} />
            <Browse kind="folder" value={folder} onPick={setFolder} />
            <Button type="submit" disabled={!folder.trim() || fromFolder.isPending}>{t("data.register")}</Button>
          </div>
          <p className="mb-0 text-xs text-muted">{t("data.from_server_hint")}</p>
          {classify && <label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={sorted} onChange={(e) => setSorted(e.target.checked)} />{t("data.folder_classes", about(task))}</label>}
        </form>
        {classify && <p className="m-0 text-xs text-muted">{t("data.folder_classes_zip", about(task))}</p>}
        {res && <p role="status" className="m-0 text-sm text-accent">{t("data.added", { count: res.added })}{"classed" in res && res.classed ? ` ${t("data.classed", { count: res.classed, ...about(task) })}` : ""}</p>}
        {(upload.error || fromFolder.error) && <ErrorBox error={upload.error ?? fromFolder.error} />}
      </div>
    </Modal>
  );
}

const FORMATS = ["coco", "yolo", "voc", "mot"] as const;
/** Formats a project can exchange: image classes travel only in COCO-style classification files. */
const TASK_FORMATS: Record<string, readonly string[]> = { rotated: ["coco", "dota", "yolo"], ocr: ["icdar", "coco"], anomaly: ["mvtec", "coco"], panoptic: ["coco"], vos: ["davis"], classify: ["folders", "coco"], video: ["folders", "coco"], semantic_seg: ["masks", "coco"] };
const formatsFor = (task: string): readonly string[] => TASK_FORMATS[task] ?? (task === "keypoint" ? (["coco"] as const) : FORMATS);
const exportFormatsFor = (task: string): readonly string[] => (task === "keypoint" ? (["coco", "pose"] as const) : task === "semantic_seg" ? (["masks"] as const) : task === "video" ? (["coco"] as const) : formatsFor(task));
const formatHint = (task: string, format: string) => (format === "folders" ? "data.format_hint_folders" : oneClass(task) ? "data.format_hint_classes" : task === "keypoint" ? "data.format_hint_keypoints" : task === "semantic_seg" ? (format === "coco" ? "data.format_hint_outlines" : "data.format_hint_masks") : TASK_FORMATS[task] ? `data.format_hint_${task}_${format}` : `data.format_hint_${format}`);

function ImportDialog({ open, onClose, id, task }: { open: boolean; onClose: () => void; id: number; task: string }) {
  const { t } = useTranslation();
  const classify = oneClass(task);
  const [format, setFormat] = useState<string>(formatsFor(task)[0]);
  const [mode, setMode] = useState<"replace" | "append">("replace");
  const [file, setFile] = useState<File | null>(null);
  const [polygons, setPolygons] = useState(true); // a detector is trained on the boxes around them
  const run = useMutation({ mutationFn: () => ann.importFile(id, file!, format, mode, format === "coco" && polygons && !classify) });
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { run.reset(); onClose(); } }} title={t("data.import")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (file) run.mutate(); }}>
        <Field label={t("data.format")} htmlFor="im-format" hint={t(formatHint(task, format), about(task))}>
          <select id="im-format" value={format} onChange={(e) => setFormat(e.target.value)} className={inputCls}>
            {formatsFor(task).map((f) => <option key={f} value={f}>{t(`data.fmt_${f}`)}</option>)}
          </select>
        </Field>
        <Field label={t("data.file")} htmlFor="im-file">
          <input id="im-file" type="file" accept=".json,.zip,.txt,.xml" onChange={(e) => setFile(e.target.files?.[0] ?? null)} className="text-sm" />
          {!["folders", "masks", "mot", "davis"].includes(format) && <p className="m-0 text-xs text-muted">{t("data.import_pictures")}</p>}
        </Field>
        {task !== "semantic_seg" && task !== "panoptic" && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={mode === "append"} onChange={(e) => setMode(e.target.checked ? "append" : "replace")} />{t(classify ? "data.append_classes" : "data.append")}</label>}
        {format === "coco" && task === "detect" && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={polygons} onChange={(e) => setPolygons(e.target.checked)} />{t("data.keep_polygons")}</label>}
        {run.data && (
          <p role="status" className="m-0 text-sm text-accent">
            {task === "semantic_seg" ? t("data.imported_masks", { count: run.data.items }) : t(classify ? "data.imported_classes" : task === "keypoint" ? "data.imported_kpt" : task === "vos" ? "data.imported_vos" : task === "panoptic" ? "data.imported_panoptic" : "data.imported", { items: run.data.items, boxes: run.data.annotations, ...about(task) })}
            {!!run.data.added && <> {t("data.added", { count: run.data.added })}</>}
            {run.data.unmatched_count > 0 && <span className="text-gold"> {t("data.unmatched", { count: run.data.unmatched_count })}</span>}
          </p>
        )}
        {run.error && <ErrorBox error={run.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={!file || run.isPending}>{t("data.import")}</Button></div>
      </form>
    </Modal>
  );
}

function ExportDialog({ open, onClose, id, task }: { open: boolean; onClose: () => void; id: number; task: string }) {
  const { t } = useTranslation();
  const [format, setFormat] = useState<string>(exportFormatsFor(task)[0]);
  const [allItems, setAll] = useState(false);
  const [step, setStep] = useState(1);
  const [pending, setPending] = useState(false);
  return (
    <Modal open={open} onOpenChange={(o) => !o && onClose()} title={t("data.export")}>
      <div className="flex flex-col gap-4">
        <Field label={t("data.format")} htmlFor="ex-format">
          <select id="ex-format" value={format} onChange={(e) => setFormat(e.target.value)} className={inputCls}>
            {exportFormatsFor(task).map((f) => <option key={f} value={f}>{t(`data.fmt_${f}`)}</option>)}
          </select>
        </Field>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={allItems} onChange={(e) => setAll(e.target.checked)} />{t("data.export_all")}</label>
        {task === "keypoint" && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={pending} onChange={(e) => setPending(e.target.checked)} />{t("data.export_pending")}</label>}
        {task === "detect" || !task ? <FrameStep id="ex-step" value={step} onChange={setStep} /> : <p className="m-0 text-[13px] text-muted">{t(format === "pose" ? "data.format_hint_pose" : formatHint(task, format), about(task))}</p>}
        <div className="flex justify-end">
          <a href={ann.exportUrl(id, format, allItems, step, pending)} download className="inline-flex h-10 items-center rounded-[10px] bg-accent px-4 text-sm font-bold text-accent-ink no-underline hover:bg-accent-hi">{t("data.download")}</a>
        </div>
      </div>
    </Modal>
  );
}

// tasks a project's labels also serve in training: a keypoint project's instance boxes train the detector of a
// detect → keypoints pipeline, the classes of a box project's images a multi-label classifier, ...
const ALSO_TRAINS: Record<string, string[]> = { keypoint: ["detect"], detect: ["multilabel", "rotated"], classify: ["retrieval"], action: ["video", "interaction"] };
// their pre-labelling needs a model of the task, not a detector
const KIT_TASKS = ["rotated", "ocr", "anomaly", "panoptic", "vos"];

/** Whether a recipe of ``recipeTask`` can pre-label (or, with ``training``, train on) a project of ``projectTask``. */
export function fitsProject(recipeTask: string | undefined | null, projectTask: string, training = false): boolean {
  const r = recipeTask ?? "detect";
  if (training && ALSO_TRAINS[projectTask]?.includes(r)) return true;
  return r === projectTask || (projectTask === "detect" && r === "instance_seg");
}

function useRecipes(open: boolean) {
  return useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: open });
}

/** Recipes with official weights first, those that only try a path last. */
function publishedFirst(rows: Recipe[]): Recipe[] {
  const rank = (r: Recipe) => (r.weights ? 0 : /_smoke|_synthetic/.test(r.id) ? 2 : 1);
  return [...rows].sort((a, b) => rank(a) - rank(b));
}

function PrelabelDialog({ open, onClose, d }: { open: boolean; onClose: () => void; d: DatasetInfo }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const recipes = useRecipes(open);
  const trained = useQuery({ queryKey: ["jobs", "trained"], queryFn: () => api.jobs({ status: ["done"], limit: 100 }), enabled: open });
  const [picked, setSource] = useState<"job" | "recipe" | null>(null);
  const [jobId, setJobId] = useState<number | null>(null);
  const [recipe, setRecipe] = useState("builtin/recipes/yolox_s_coco.yaml");
  const [weights, setWeights] = useState("yolox_s");
  const classify = oneClass(d.project.task);
  const seg = d.project.task === "semantic_seg";
  const kpt = d.project.task === "keypoint";
  const kit = KIT_TASKS.includes(d.project.task), vos = d.project.task === "vos";
  const imageLevel = classify || seg || kpt || kit; // no video frames or error analysis (keypoints: points inside drawn boxes)
  // models of the project's kind (a job whose recipe is unknown stays listed)
  const taskOf = new Map((recipes.data ?? []).map((r) => [r.id, r.task ?? "detect"]));
  const onThis = (j: Job) => j.overrides.some((o) => d.snapshots.some((s) => o.includes(s.path.replace(/\\/g, "/") + "/")));
  const trainJobs = (trained.data?.jobs ?? []).filter((j) => j.kind === "train"
    && (!j.recipe_id || !taskOf.has(j.recipe_id) || fitsProject(taskOf.get(j.recipe_id), d.project.task)))
    .sort((a, b) => Number(onThis(b)) - Number(onThis(a))); // trained on this dataset first
  // until a model was trained on this dataset, and for video objects, a published one is the better guess
  // (a class list of its own is known only to a model trained on it)
  const ownOnly = classify || seg || ["rotated", "panoptic", "anomaly"].includes(d.project.task);
  const source = picked ?? (ownOnly ? "job" : d.project.task === "vos" || (trained.data && !(trainJobs.length && (d.project.task !== "detect" || onThis(trainJobs[0])))) ? "recipe" : "job");
  const chooseRecipe = (id: string) => { setRecipe(id); setWeights(recipes.data?.find((r) => r.id === id)?.weights ?? ""); };
  const [conf, setConf] = useState(classify ? 0 : seg ? 0.5 : kpt ? 0.2 : 0.3);
  const [videoStep, setVideoStep] = useState(5);
  const [mode, setMode] = useState("unlabeled");
  const [pieces, setPieces] = useState(false); // of a long video, instead of the whole
  const [seconds, setSeconds] = useState("2");
  const stretch = d.project.task === "video" && pieces ? Number(seconds) || 0 : undefined;
  const useJob = source === "job" && trainJobs.length > 0;
  const fitting = (recipes.data ?? []).filter((r) => fitsProject(r.task, d.project.task));
  useEffect(() => {
    if (open && imageLevel && fitting.length && !fitting.some((r) => r.id === recipe)) { const first = (vos && fitting.find((r) => r.id.endsWith("stcn_davis.yaml"))) || publishedFirst(fitting)[0]; setRecipe(first.id); setWeights(vos ? "" : first.weights ?? ""); }
  }, [open, imageLevel, fitting, recipe, vos]);
  const run = useMutation({
    mutationFn: () => ann.prelabel(d.id, useJob ? { job_id: jobId ?? trainJobs[0].id, conf, mode, video_step: videoStep, stretch } : { recipe, weights: weights || undefined, conf, mode, video_step: videoStep, stretch }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { run.reset(); onClose(); } }} title={t("data.prelabel")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        <p className="m-0 text-[13px] text-muted">{t(classify ? "data.prelabel_hint_classify" : kit ? `data.prelabel_hint_${d.project.task}` : seg ? "data.prelabel_hint_seg" : kpt ? "data.prelabel_hint_kpt" : "data.prelabel_hint", about(d.project.task))}</p>
        <div role="radiogroup" className="flex gap-1 rounded-[10px] bg-inner p-1">
          {(["job", "recipe"] as const).map((m) => (
            <button key={m} type="button" role="radio" aria-checked={source === m} onClick={() => setSource(m)}
              className={clsx("h-9 flex-1 rounded-lg text-sm", source === m ? "bg-panel text-text shadow" : "text-muted")}>{t(`data.src_${m}`)}</button>
          ))}
        </div>
        {source === "job" ? (
          trainJobs.length ? (
            <Field label={t("data.trained_job")} htmlFor="pl-job">
              <select id="pl-job" value={jobId ?? trainJobs[0].id} onChange={(e) => setJobId(Number(e.target.value))} className={inputCls}>
                {trainJobs.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}
              </select>
            </Field>
          ) : <p className="m-0 text-sm text-gold">{t(ownOnly ? "data.no_trained_own" : "data.no_trained", about(d.project.task))}</p>
        ) : (
          <>
            <Field label={t("inf.recipe")} htmlFor="pl-recipe">
              <select id="pl-recipe" value={recipe} onChange={(e) => chooseRecipe(e.target.value)} className={inputCls}>
                {publishedFirst(fitting).map((r) => <option key={r.id} value={r.id}>{r.name}{r.task && r.task !== "detect" ? ` · ${t(`task.${r.task}`)}` : ""}</option>)}
              </select>
            </Field>
            <Field label={t("inf.weights")} htmlFor="pl-weights" hint={t(vos ? "data.vos_weights_hint" : d.project.task === "ocr" || d.project.task === "anomaly" ? "data.kit_weights_hint" : imageLevel ? "data.class_map_hint" : "data.class_match_hint")}>
              <div className="flex gap-2"><input id="pl-weights" value={weights} onChange={(e) => setWeights(e.target.value)} className={inputCls} /><Browse kind="weights" onPick={setWeights} /></div>
            </Field>
          </>
        )}
        {!vos && d.project.task !== "anomaly" && <Field label={`${t("inf.conf")} ${conf.toFixed(2)}`} htmlFor="pl-conf" hint={seg ? t("data.seg_conf_hint") : kpt ? t("data.kpt_conf_hint") : undefined}>
          <input id="pl-conf" type="range" min={0} max={0.95} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} />
        </Field>}
        {!vos && <Field label={t("data.mode", about(d.project.task))} htmlFor="pl-mode" hint={t(kit ? `data.kit_mode_hint_${mode}` : seg ? `data.seg_mode_hint_${mode}` : kpt ? `data.kpt_mode_hint_${mode}` : `data.mode_hint_${mode}`, about(d.project.task))}>
          <select id="pl-mode" value={mode} onChange={(e) => setMode(e.target.value)} className={inputCls}>
            {(imageLevel ? ["unlabeled", "all"] : ["unlabeled", "all", "analyze"]).map((m) => <option key={m} value={m}>{t(`data.mode_${m}`, about(d.project.task))}</option>)}
          </select>
        </Field>}
        {d.project.task === "video" && (
          <div className="flex flex-col gap-2">
            <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={pieces} onChange={(e) => setPieces(e.target.checked)} />{t("cuts.pre")}</label>
            {pieces && <Field label={t("cuts.pre_seconds")} htmlFor="pl-stretch" hint={t("cuts.pre_hint")}>
              <input id="pl-stretch" type="number" min={0.1} max={3600} step="any" required value={seconds} onChange={(e) => setSeconds(e.target.value)} className={inputCls} />
            </Field>}
          </div>
        )}
        {mode !== "analyze" && !imageLevel && !!d.videos && <FrameStep id="pl-step" value={videoStep} onChange={setVideoStep} hint={t("data.video_step_hint")} />}
        {run.data && <p role="status" className="m-0 text-sm text-accent">{t("data.queued")} <Link to={`/experiments/${run.data.id}`}>#{run.data.id}</Link></p>}
        {run.error && <ErrorBox error={run.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={run.isPending || (source === "job" ? !trainJobs.length : !vos && !weights.trim())}>{t("data.queue")}</Button></div>
      </form>
    </Modal>
  );
}

/** The dataset of the first steps (cvlib/annotate/practice.py) and the tiny model that trains on it without a GPU. */
const PRACTICE = "Practice shapes";
const PRACTICE_RECIPE = "builtin/recipes/yolox_synthetic_smoke.yaml";

/** Small recipes made for own data, the first choice of their tasks (detection: see TrainDialog). */
const START_WITH: Record<string, string> = { classify: "builtin/recipes/resnet18_cls.yaml", video: "builtin/recipes/r2plus1d_r18_video.yaml", semantic_seg: "builtin/recipes/resnet18_seg.yaml", keypoint: "builtin/recipes/resnet18_kpt.yaml" };

/** Published weights of another model that fit all but the new parts of a recipe without weights of its own. */
const CLOSE_WEIGHTS: Record<string, string> = { "builtin/recipes/yolox_s_seg_coco.yaml": "yolox_s" };

/** The other datasets of the project, with their counts. */
function useSiblings(d: DatasetInfo, enabled: boolean): DatasetInfo[] {
  const projects = useQuery({ queryKey: ["ann", "projects"], queryFn: ann.projects, enabled, staleTime: 0 });
  const ids = (projects.data?.find((p) => p.id === d.project_id)?.datasets ?? []).filter((x) => x.id !== d.id).map((x) => x.id);
  return useQueries({ queries: ids.map((id) => ({ queryKey: ["ann", "dataset", id], queryFn: () => ann.dataset(id), enabled })) }).flatMap((q) => (q.data ? [q.data] : []));
}

export function TrainDialog({ open, onClose, d, snapshot }: { open: boolean; onClose: () => void; d: DatasetInfo; snapshot: Snapshot | null }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const recipes = useRecipes(open);
  const [val, setVal] = useState(0.2);
  const [test, setTest] = useState(0);
  const [by, setBy] = useState<GroupBy>("");
  const [step, setStep] = useState(5);
  const [also, setAlso] = useState<number[]>([]);
  const more = useSiblings(d, open && !snapshot);
  const [recipe, setRecipe] = useState(d.project.name === PRACTICE ? PRACTICE_RECIPE : START_WITH[d.project.task] ?? "builtin/recipes/yolox_s_voc.yaml");
  const [typed, setWeights] = useState<string | null>(null); // null: what is known for the recipe
  const [epochs, setEpochs] = useState("");
  const [size, setSize] = useState(""); // of a batch
  const classify = oneClass(d.project.task);
  const seg = d.project.task === "semantic_seg";
  const kpt = d.project.task === "keypoint";
  const action = d.project.task === "action";
  const kit = KIT_TASKS.includes(d.project.task), counted = READY_TASKS.includes(d.project.task);
  const [partial, setPartial] = useState(false);
  const small = START_WITH[d.project.task];
  const fitting = (recipes.data ?? []).filter((r) => fitsProject(r.task, d.project.task, true))
    .sort((a, b) => Number(b.id === small) - Number(a.id === small) || Number((a.task ?? "detect") !== d.project.task) - Number((b.task ?? "detect") !== d.project.task) || Number(a.id.includes("_smoke")) - Number(b.id.includes("_smoke"))); // the project's own task first, recipes that only try a path last
  useEffect(() => {
    if (open && (classify || seg || kpt || action || kit) && fitting.length && !fitting.some((r) => r.id === recipe)) setRecipe(fitting[0].id);
    // a keypoint project trains its keypoint model or, on the same boxes, a detector
  }, [open, classify, seg, kpt, action, kit, fitting, recipe]);
  const chosen = recipes.data?.find((r) => r.id === recipe);
  const start = chosen?.pretrained;
  const official = chosen?.weights || CLOSE_WEIGHTS[recipe] || "";
  const weights = typed ?? official;
  const own = weights.trim() || start?.source || start?.path;
  const stats = useQuery({ queryKey: ["ann", "stats", d.id, "train", open, also], queryFn: () => ann.stats(d.id, also), placeholderData: (p) => p, enabled: open && (classify || seg || kpt || counted) && !snapshot });
  const ready = stats.data?.readiness;
  const kptReady = stats.data?.keypoints;
  const readiness = stats.data?.classification;
  const segReady = stats.data?.segmentation;
  const segUsable = segReady ? segReady.counts.valid + (partial ? segReady.counts.partial : 0) : 0;
  const run = useMutation({
    mutationFn: async () => {
      const snap = snapshot ?? (await ann.snapshot(d.id, { val_fraction: val, ...(test ? { test_fraction: test } : {}), ...(by ? { group_by: by } : {}), ...(also.length ? { also } : {}), frame_step: step, ...(seg ? { include_partial: partial } : {}) }));
      return ann.train(snap.id, { recipe, weights: weights.trim() || undefined, overrides: [...(epochs ? [`schedule.epochs=${epochs}`] : []), ...(size ? [`train.batch=${size}`] : [])] });
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
  const all = [d, ...more.filter((x) => also.includes(x.id))];
  const done = all.reduce((n, x) => n + x.status_counts.done + x.status_counts.reviewed, 0);
  const pending = all.reduce((n, x) => n + (x.pending_done ?? 0), 0), videos = all.some((x) => x.videos);
  const trainImages = snapshot ? null : Math.round(done * (1 - val - test)); // of a project of still pictures
  const batch = Number(size) || chosen?.batch;
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { run.reset(); onClose(); } }} title={t("data.snapshot_train")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        <p className="m-0 text-[13px] text-muted">{snapshot ? t("data.train_existing", { name: snapshot.name }) : classify ? t("data.snapshot_hint_classify", about(d.project.task)) : seg ? t("data.snapshot_hint_seg") : kpt ? t("data.snapshot_hint_kpt") : action ? t("act.snapshot_hint") : counted ? t(`data.r_${d.project.task}_rule`) : t("data.snapshot_hint", { count: done })}</p>
        {!snapshot && more.length > 0 && (
          <fieldset className="m-0 flex flex-col gap-1.5 border-0 p-0 text-sm" data-testid="also">
            <legend className="mb-1.5 p-0">{t("data.also")}</legend>
            {more.map((x) => (
              <label key={x.id} className="flex items-center gap-2">
                <input type="checkbox" checked={also.includes(x.id)} onChange={(e) => setAlso((a) => (e.target.checked ? [...a, x.id] : a.filter((i) => i !== x.id)))} />
                <span className="min-w-0 truncate">{x.name}</span>{x.project.task !== "action" && <span className="text-xs text-muted">{t("data.also_done", { n: x.status_counts.done + x.status_counts.reviewed })}</span>}
              </label>
            ))}
            <p className="m-0 text-xs text-muted">{t("data.also_hint")}</p>
          </fieldset>
        )}
        {classify && !snapshot && (readiness ? <div className="rounded-lg border border-line p-3"><ClassReadiness c={readiness} task={d.project.task} compact /></div> : <Loading />)}
        {counted && !snapshot && (ready ? <div className="rounded-lg border border-line p-3"><ReadinessList c={ready} task={d.project.task} compact /></div> : <Loading />)}
        {kpt && !snapshot && (kptReady ? <div className="rounded-lg border border-line p-3"><KptReadiness c={kptReady} compact /></div> : <Loading />)}
        {seg && !snapshot && (segReady ? <div className="rounded-lg border border-line p-3"><SegReadiness c={segReady} compact /></div> : <Loading />)}
        {seg && !snapshot && (
          <label className="flex items-start gap-2 text-sm"><input type="checkbox" checked={partial} onChange={(e) => setPartial(e.target.checked)} className="mt-0.5" data-testid="include-partial" />
            <span>{t("data.include_partial", { count: segReady?.counts.partial ?? 0 })}<span className="block text-xs text-muted">{t("data.include_partial_hint")}</span></span>
          </label>
        )}
        {classify && snapshot?.counts.skipped && (
          <p className="m-0 text-[13px] text-muted">{t("data.snapshot_skipped", { list: Object.entries(snapshot.counts.skipped).filter(([, n]) => n > 0).map(([k, n]) => `${t(`data.ready_short_${k}`)} ${n}`).join(", ") || "—" })}</p>
        )}
        {!snapshot && (
          <SplitFields id={d.id} val={val} onVal={setVal} test={test} onTest={setTest} by={by} onBy={setBy} min={action ? 0.05 : 0}
            single={d.project.task === "anomaly"} groups={!action && d.project.task !== "interaction"} />
        )}
        {!snapshot && done > 0 && (val === 0 || done === 1) && <p role="alert" className="m-0 text-sm text-gold">{t(done === 1 ? "data.no_val_single" : "data.no_val")}</p>}
        {d.project.task === "detect" && !snapshot && pending > 0 && <p role="alert" className="m-0 text-sm text-gold">{t("data.pending_done", { count: pending })}</p>}
        {!snapshot && !classify && !seg && !kpt && !action && !kit && videos && <FrameStep id="tr-step" value={step} onChange={setStep} />}
        <Field label={t("inf.recipe")} htmlFor="tr-recipe" hint={t(kpt ? "data.recipe_hint_kpt" : action ? "act.recipe_hint" : "data.recipe_hint")}>
          <select id="tr-recipe" value={recipe} onChange={(e) => { setRecipe(e.target.value); setWeights(null); }} className={inputCls}>
            {fitting.map((r) => <option key={r.id} value={r.id}>{r.name}{r.task && r.task !== "detect" ? ` · ${t(`task.${r.task}`)}` : ""}</option>)}
          </select>
        </Field>
        {!action && (
          <Field label={t("data.init_weights")} htmlFor="tr-weights" hint={t("data.init_weights_hint")}>
            <p className={clsx("m-0 text-xs", own ? "text-accent" : "text-gold")} data-testid="tr-start">{own ? t("data.starts_from", { name: own }) : t("data.starts_random")}</p>
            <div className="flex gap-2"><input id="tr-weights" value={weights} onChange={(e) => setWeights(e.target.value)} className={inputCls} /><Browse kind="weights" onPick={setWeights} /></div>
          </Field>
        )}
        <div className="grid grid-cols-2 gap-4">
          <Field label={t("data.epochs")} htmlFor="tr-epochs">
            <input id="tr-epochs" type="number" min={1} value={epochs} onChange={(e) => setEpochs(e.target.value)} placeholder={chosen?.epochs ? t("data.from_recipe_n", { n: chosen.epochs }) : t("data.from_recipe")} className={inputCls} />
          </Field>
          <Field label={t("data.batch")} htmlFor="tr-size">
            <input id="tr-size" type="number" min={1} value={size} onChange={(e) => setSize(e.target.value)} placeholder={chosen?.batch ? t("data.from_recipe_n", { n: chosen.batch }) : t("data.from_recipe")} className={inputCls} />
          </Field>
        </div>
        <p className="-mt-2 mb-0 text-xs text-muted">{t("data.batch_hint")}</p>
        {batch != null && !videos && trainImages != null && trainImages > 0 && batch > trainImages && <p className="m-0 text-xs text-muted" data-testid="tr-batch">{t("data.big_batch", { batch, count: trainImages })}</p>}
        {run.data && <p role="status" className="m-0 text-sm text-accent">{t("data.queued")} <Link to={`/experiments/${run.data.id}`}>#{run.data.id}</Link></p>}
        <WarningList items={run.data?.warnings} />
        {run.error && <ErrorBox error={run.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={run.isPending || (!snapshot && !done && !seg && !action) || (classify && !snapshot && !readiness?.counts.labeled) || (seg && !snapshot && segUsable < 1) || (kpt && !snapshot && !kptReady?.instances.usable) || (counted && !snapshot && (!ready?.used || !!ready.warnings?.length))}>{t("data.queue")}</Button></div>
      </form>
    </Modal>
  );
}

/** "occluded:bool, weather:select(sunny|rain), note:text" <-> attribute definitions. */
export function formatAttrs(attrs: AttrDef[]): string {
  return attrs.map((a) => `${a.name}:${a.type}${a.type === "select" ? `(${(a.options ?? []).join("|")})` : ""}`).join(", ");
}
export function parseAttrs(text: string): AttrDef[] {
  return text.split(",").map((s) => s.trim()).filter(Boolean).map((s) => {
    const m = /^([^:]+?)\s*(?::\s*(bool|select|text)\s*(?:\(([^)]*)\))?)?$/.exec(s);
    if (!m) throw new Error(s);
    const type = (m[2] ?? "bool") as AttrDef["type"];
    return { name: m[1].trim(), type, ...(type === "select" ? { options: (m[3] ?? "").split("|").map((o) => o.trim()).filter(Boolean) } : {}) };
  });
}

/** Give edited tag names their old ids: by name, else by position for a renamed tag, so its uses stay attached. */
export function matchTags(old: { id: number; name: string }[], names: string[]): { id?: number; name: string }[] {
  const byName = new Map(old.map((x) => [x.name, x.id]));
  const taken = new Set(names.map((n) => byName.get(n)).filter((id) => id != null));
  return names.map((name, i) => {
    let id = byName.get(name);
    if (id == null && old[i] && !names.includes(old[i].name) && !taken.has(old[i].id)) {
      id = old[i].id;
      taken.add(id);
    }
    return { id, name };
  });
}

function LabelsDialog({ open, onClose, d }: { open: boolean; onClose: () => void; d: DatasetInfo }) {
  const { t } = useTranslation();
  const [rows, setRows] = useState<(Partial<Label> & { attrText: string })[]>([]);
  const [tags, setTags] = useState("");
  useEffect(() => {
    if (open) {
      setRows(d.project.labels.map((l) => ({ ...l, attrText: formatAttrs(l.attributes) })));
      setTags(d.project.tags.map((x) => x.name).join(", "));
    }
  }, [open, d.project]);
  const save = useMutation({
    mutationFn: () => {
      const labels = rows.filter((r) => r.name?.trim()).map(({ attrText, ...r }) => ({ ...r, attributes: parseAttrs(attrText) }));
      return ann.patchProject(d.project.id, { labels, tags: matchTags(d.project.tags, parseNames(tags)) });
    },
    onSuccess: onClose,
  });
  const set = (i: number, patch: Partial<Label> & { attrText?: string }) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  if (["classify", "video", "semantic_seg", "panoptic", "anomaly"].includes(d.project.task)) return <ClassesDialog open={open} onClose={onClose} d={d} />;
  if (d.project.task === "keypoint") return <SkeletonDialog open={open} onClose={onClose} d={d} />;
  return (
    <Modal open={open} onOpenChange={(o) => !o && onClose()} title={t("data.edit_labels")} wide>
      <form className="flex flex-col gap-3" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
        <p className="m-0 text-[13px] text-muted">{t("data.labels_edit_hint")}</p>
        {rows.map((r, i) => (
          <div key={r.id ?? `new-${i}`} className="flex items-center gap-2">
            <span className="num w-5 text-right text-xs text-muted">{i < 9 ? i + 1 : ""}</span>
            <input type="color" value={r.color ?? "#4fd1c5"} onChange={(e) => set(i, { color: e.target.value })} aria-label={t("data.color")} className="h-9 w-10 shrink-0 rounded border border-line2 bg-inner" />
            <input value={r.name ?? ""} onChange={(e) => set(i, { name: e.target.value })} aria-label={t("data.label_name")} className={clsx(compactCls, "w-40")} />
            <input value={r.attrText} onChange={(e) => set(i, { attrText: e.target.value })} placeholder="occluded:bool, weather:select(sunny|rain)" aria-label={t("data.attributes")} className={clsx(compactCls, "flex-1")} />
            <button type="button" onClick={() => setRows((rs) => rs.filter((_, j) => j !== i))} aria-label={t("common.delete")} className="h-9 w-9 rounded-lg text-muted hover:bg-hover">×</button>
          </div>
        ))}
        <div><Button onClick={() => setRows((rs) => [...rs, { name: "", attrText: "" }])}>{t("data.add_label")}</Button></div>
        <Field label={t("data.tags")} hint={t("data.tags_hint")} htmlFor="lb-tags">
          <input id="lb-tags" value={tags} onChange={(e) => setTags(e.target.value)} className={inputCls} />
        </Field>
        {save.error && <ErrorBox error={save.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={save.isPending}>{t("common.save")}</Button></div>
      </form>
    </Modal>
  );
}

export function ClassesDialog({ open, onClose, d }: { open: boolean; onClose: () => void; d: DatasetInfo }) {
  const { t } = useTranslation();
  const seg = d.project.task === "semantic_seg"; // segmentation classes are the project labels (ids in the masks)
  const action = d.project.task === "action"; // so are the classes of action segments
  const panoptic = d.project.task === "panoptic", anomaly = d.project.task === "anomaly";
  const byLabel = seg || action || panoptic || anomaly;
  const [rows, setRows] = useState<{ id?: number; name: string; color?: string; isthing?: boolean }[]>([]);
  useEffect(() => { if (open) setRows(byLabel ? d.project.labels.map((x) => ({ id: x.id, name: x.name, color: x.color, ...(panoptic ? { isthing: x.isthing !== false } : {}) })) : d.project.tags.map((x) => ({ id: x.id, name: x.name, color: x.color }))); }, [open, d.project, byLabel, panoptic]);
  const save = useMutation({
    mutationFn: () => {
      const keep = rows.filter((r) => r.name.trim()).map((r) => ({ ...r, name: r.name.trim() }));
      return ann.patchProject(d.project.id, byLabel ? { labels: keep.map((r) => ({ ...r, attributes: [] })) } : { tags: keep });
    },
    onSuccess: onClose,
  });
  const set = (i: number, patch: { name?: string; color?: string; isthing?: boolean }) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  return (
    <Modal open={open} onOpenChange={(o) => !o && onClose()} title={t(anomaly ? "data.edit_defects" : "data.edit_classes")}>
      <form className="flex flex-col gap-3" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
        <p className="m-0 text-[13px] text-muted">{t(action ? "act.classes_edit_hint" : panoptic ? "data.panoptic_classes_edit_hint" : anomaly ? "data.defects_hint" : seg ? "data.seg_classes_edit_hint" : "data.classes_edit_hint")}</p>
        {rows.map((r, i) => (
          <div key={r.id ?? `new-${i}`} className="flex items-center gap-2">
            <span className="num w-5 text-right text-xs text-muted">{i < 9 ? i + 1 : ""}</span>
            <input type="color" value={r.color ?? "#4fd1c5"} onChange={(e) => set(i, { color: e.target.value })} aria-label={t("data.color")} className="h-9 w-10 shrink-0 rounded border border-line2 bg-inner" />
            <input value={r.name} onChange={(e) => set(i, { name: e.target.value })} aria-label={t("data.class_name")} className={clsx(compactCls, "flex-1")} />
            {panoptic && (
              <select value={r.isthing === false ? "stuff" : "thing"} onChange={(e) => set(i, { isthing: e.target.value === "thing" })} aria-label={t("data.kind_of", { name: r.name })} className={compactCls}>
                <option value="thing">{t("mask.thing")}</option><option value="stuff">{t("mask.stuff")}</option>
              </select>
            )}
            <button type="button" onClick={() => setRows((rs) => rs.filter((_, j) => j !== i))} aria-label={t("common.delete")} className="h-9 w-9 rounded-lg text-muted hover:bg-hover">×</button>
          </div>
        ))}
        <div><Button onClick={() => setRows((rs) => [...rs, { name: "" }])}>{t("data.add_class")}</Button></div>
        {save.error && <ErrorBox error={save.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={save.isPending}>{t("common.save")}</Button></div>
      </form>
    </Modal>
  );
}

/** Edit the project's skeleton. Once instances exist, renaming, appending points, edges, flip pairs and sigmas
 * are allowed; moving or removing points is refused (the server names the difference). */
function SkeletonDialog({ open, onClose, d }: { open: boolean; onClose: () => void; d: DatasetInfo }) {
  const { t } = useTranslation();
  const label = d.project.labels[0];
  const current = label?.skeleton ?? { keypoints: [], edges: [], flip_pairs: [] };
  const [name, setName] = useState(label?.name ?? "");
  const [sk, setSk] = useState<Skeleton>(current);
  const [errors, setErrors] = useState<string[]>([]);
  const stats = useQuery({ queryKey: ["ann", "stats", d.id, "skeleton", open], queryFn: () => ann.stats(d.id), enabled: open });
  const hasInstances = (stats.data?.keypoints?.instances.total ?? 0) > 0;
  useEffect(() => { if (open) setName(label?.name ?? ""); }, [open, label]);
  const save = useMutation({
    mutationFn: () => ann.patchProject(d.project.id, { labels: [{ ...label, name: name.trim(), skeleton: { ...sk, name: name.trim() } }] }),
    onSuccess: onClose,
  });
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { save.reset(); onClose(); } }} title={t("data.edit_skeleton")} wide>
      {open && stats.data && (
        <form className="flex flex-col gap-3" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
          <p className="m-0 text-[13px] text-muted">{t(hasInstances ? "data.skeleton_edit_locked" : "data.skeleton_edit_hint")}</p>
          <Field label={t("data.kpt_category")} htmlFor="sk-cat">
            <input id="sk-cat" value={name} onChange={(e) => setName(e.target.value)} className={inputCls} />
          </Field>
          <SkeletonEditor value={current} locked={hasInstances ? current : null} onChange={(s, errs) => { setSk(s); setErrors(errs); }} idPrefix="sk-edit" />
          {errors.length > 0 && <ul role="alert" className="m-0 list-disc pl-5 text-xs text-red" data-testid="skeleton-errors">{errors.map((e) => <li key={e}>{e}</li>)}</ul>}
          {save.error && <ErrorBox error={save.error} />}
          <div className="flex justify-end"><Button type="submit" variant="primary" disabled={save.isPending || errors.length > 0 || !name.trim()}>{t("common.save")}</Button></div>
        </form>
      )}
    </Modal>
  );
}

function FrameStep({ id, value, onChange, hint }: { id: string; value: number; onChange: (v: number) => void; hint?: string }) {
  const { t } = useTranslation();
  return (
    <Field label={t("data.frame_step")} htmlFor={id} hint={hint ?? t("data.frame_step_hint")}>
      <input id={id} type="number" min={1} value={value} onChange={(e) => onChange(Math.max(1, Number(e.target.value) || 1))} className={inputCls} />
    </Field>
  );
}
