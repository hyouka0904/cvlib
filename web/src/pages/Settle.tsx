// Two people labelled the same files: side by side, one decision after the other, written into the first dataset.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import type { TFunction } from "i18next";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router-dom";

import { Timeline } from "../components/ActionPanels";
import { Button, Card, Empty, ErrorBox, Loading, PageHeader, Tag } from "../components/ui";
import { ann, openCompared, type ActionDifferences, type Agreement, type Ann, type DatasetInfo, type Differences, type Drawn, type Item, type Take } from "../lib/annotate";
import { adopt, inConflict, Superseded } from "../lib/conflict";
import { rotatedCorners } from "../lib/editor";
import { all, labelledFrames, nextOpen, options, taken, type Choice, type Choices } from "../lib/settle";
import { shapesAt } from "../lib/video";

const SIDES = ["first", "second"] as const;

export function Settle() {
  const { t } = useTranslation();
  const { id, other } = useParams();
  const a = Number(id), b = Number(other);
  const qc = useQueryClient();
  const data = useQuery({ queryKey: ["ann", "dataset", a], queryFn: () => ann.dataset(a) });
  const key = ["ann", "settle", a, b];
  const rep = useQuery({ queryKey: key, queryFn: () => ann.agreement(a, b), staleTime: Infinity, gcTime: 0 });
  const [picked, setPicked] = useState<number | null>(null);
  const files = rep.data?.files.filter((f) => f.differs) ?? [];
  const file = files.find((f) => f.first === picked) ?? files.find((f) => !f.settled) ?? files[0];
  const done = files.filter((f) => f.settled).length;
  /** Note the decision here instead of comparing everything again, and go to the next open file. */
  const settled = (first: number, value: boolean) => {
    const next = files.map((f) => (f.first === first ? { ...f, settled: value } : f));
    qc.setQueryData<Agreement>(key, (r) => r && { ...r, files: r.files.map((f) => (f.first === first ? { ...f, settled: value } : f)) });
    const at = next.findIndex((f) => f.first === first);
    setPicked(value ? ([...next.slice(at), ...next.slice(0, at)].find((f) => !f.settled) ?? next[at]).first : first);
    void qc.invalidateQueries({ queryKey: ["ann"], predicate: (q) => q.queryKey[1] !== "settle" });
  };
  const error = data.error ?? rep.error;
  return (
    <>
      <Link to={`/data/${a}`} className="text-sm no-underline">← {data.data ? `${data.data.project.name} / ${data.data.name}` : t("data.title")}</Link>
      <PageHeader title={t("settle.title")} subtitle={rep.data ? t("settle.subtitle", { first: rep.data.first.name, second: rep.data.second.name }) : ""} />
      {error ? <ErrorBox error={error} /> : !rep.data || !data.data ? <Loading /> : !file ? (
        <Empty>{t(rep.data.items ? "people.all_same" : "settle.nothing")}</Empty>
      ) : (
        <div className="grid gap-5 lg:grid-cols-[260px_minmax(0,1fr)]">
          <Card title={t("settle.progress", { done, n: files.length })}>
            <ul className="m-0 flex max-h-[70vh] list-none flex-col overflow-y-auto p-0 text-sm" data-testid="settle-files">
              {files.map((f) => (
                <li key={f.first}>
                  <button type="button" aria-current={f.first === file.first} onClick={() => setPicked(f.first)} title={f.name}
                    className={clsx("flex w-full items-center gap-2 rounded px-2 py-1 text-left", f.first === file.first ? "bg-accent-soft" : "hover:bg-hover")}>
                    <span className="min-w-0 flex-1 truncate">{f.name}</span>
                    {f.settled ? <span className="text-accent" title={t("settle.done")}>✓</span> : <span className="num text-xs text-muted">{f.score < 1 ? `${Math.round(f.score * 100)}%` : ""}</span>}
                  </button>
                </li>
              ))}
            </ul>
          </Card>
          <File key={file.first} file={file} rep={rep.data} project={data.data.project} onSettled={(v) => settled(file.first, v)} />
        </div>
      )}
    </>
  );
}

type Project = DatasetInfo["project"];

function File({ file, rep, project, onSettled }: { file: Agreement["files"][number]; rep: Agreement; project: Project; onSettled: (v: boolean) => void }) {
  const { t } = useTranslation();
  const action = file.job != null;
  const diff = useQuery({ queryKey: ["ann", "differences", rep.task, file.first, file.second], queryFn: (): Promise<Differences | ActionDifferences> => (action ? ann.actionDifferences : ann.differences)(file.first, file.second), staleTime: 0, gcTime: 0 });
  const [made, setMade] = useState<Choices>({});
  const [at, setAt] = useState<number | null>(null);
  const [step, setStep] = useState(0); // of the labelled frames of a video
  const d = diff.data;
  useEffect(() => {
    if (!d) return;
    if ("version" in d) adopt(file.first, d.version);
    setMade({});
    setAt(nextOpen(d, {}));
  }, [d, file.first, action]);
  const save = useMutation({
    mutationFn: (take: Take) => ann.settle(file.first, file.second, take, action),
    onSuccess: () => onSettled(true),
    onError: (e) => { if (e instanceof Superseded) void diff.refetch(); }, // the other version was chosen: show that one
  });
  const back = useMutation({ mutationFn: () => ann.unsettle(file.first, action), onSuccess: () => { onSettled(false); void diff.refetch(); } });
  const names = SIDES.map((k, i) => file.by[i] || rep[k].name);
  const busy = save.isPending || back.isPending || diff.isFetching;
  const choose = (row: number, c: Choice) => {
    if (!d || !options(d.rows[row]).includes(c)) return;
    const next = { ...made, [row]: c };
    setMade(next);
    setAt(nextOpen(d, next, row) ?? row);
  };
  const ready = !!d && !d.whole && nextOpen(d, made) == null;
  const keys = useRef<(e: KeyboardEvent) => void>(() => {});
  keys.current = (e) => {
    if (inConflict() || busy || !d || e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement).closest?.("input:not([type=range]), select, textarea")) return;
    const c = ({ "1": "first", "2": "second", "0": "none" } as const)[e.key];
    if (c && d.whole) { if (c !== "none") save.mutate(c); }
    else if (c && at != null) choose(at, c);
    else if (e.key === "Enter" && ready && !(e.target as HTMLElement).closest?.("button, a")) save.mutate(taken(d, made));
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);
  if (diff.error) return <ErrorBox error={diff.error} />;
  if (!d) return <Loading />;
  const row = at == null ? null : d.rows[at];
  const frames = labelledFrames(d), frame = frames[Math.min(step, frames.length - 1)];
  const same = d.rows.filter((r) => !r.differs).length;
  const failed = save.error instanceof Superseded ? null : save.error ?? back.error;
  return (
    <div className="flex min-w-0 flex-col gap-4" data-testid="settle-file">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="m-0 min-w-0 truncate text-base">{file.name}</h2>
        {file.settled && <Tag tone="accent">{t("settle.done")}</Tag>}
        {file.settled && <button type="button" className="text-sm text-muted hover:underline" disabled={busy} onClick={() => back.mutate()}>{t("settle.undo")}</button>}
        <Link to={openCompared(rep, file, "first")} className="ml-auto text-sm">{t("settle.by_hand")}</Link>
      </div>
      {!d.whole && (
        <Card title={t("settle.objects")}>
          <p className="mt-0 mb-3 text-[13px] text-muted">{t("settle.keys")}{same > 0 && ` ${t("settle.same", { n: same })}`}</p>
          <ul className="m-0 flex max-h-56 list-none flex-col gap-1 overflow-y-auto p-0 text-sm" data-testid="settle-rows">
            {d.rows.map((r, i) => r.differs && (
              <li key={i} onClick={() => setAt(i)} className={clsx("flex cursor-pointer flex-wrap items-center gap-2 rounded px-2 py-1.5", i === at ? "bg-accent-soft" : "hover:bg-hover")}>
                {(["first", "second", "none"] as const).map((c, n) => {
                  const shape = c === "none" ? null : d[c].annotations.find((x) => x.id === r[c]);
                  return (
                    <button key={c} type="button" aria-pressed={made[i] === c} disabled={busy || !options(r).includes(c)} onClick={(e) => { e.stopPropagation(); choose(i, c); }}
                      className={clsx("min-w-0 rounded-md border px-2.5 py-1 text-left", c === "none" ? "shrink-0" : "flex-1 truncate", made[i] === c ? "border-accent text-text" : "border-line text-muted", "disabled:opacity-60")}>
                      <kbd className="mr-1.5">{c === "none" ? 0 : n + 1}</kbd>{c === "none" ? t(r.first != null && r.second != null ? "settle.neither" : "settle.leave") : shape ? describe(shape, project, t) : t("people.nothing")}
                    </button>
                  );
                })}
                {r.first != null && r.second != null && r.iou < 0.7 && <span className="num w-full text-xs text-muted">{t("settle.overlap", { p: Math.round(r.iou * 100) })}</span>}
              </li>
            ))}
            {!d.rows.some((r) => r.differs) && <li className="text-muted">{t("people.all_same")}</li>}
          </ul>
          <div className="mt-3 flex justify-end"><Button variant="primary" disabled={!ready || busy} onClick={() => save.mutate(taken(d, made))}>{t("settle.save")}</Button></div>
        </Card>
      )}
      {frames.length > 1 && (
        <label className="flex items-center gap-3 text-sm">
          <span className="num shrink-0">{t("settle.frame", { f: frame + 1 })}</span>
          <input type="range" className="min-w-0 flex-1" aria-label={t("settle.frame_pick")} min={0} max={frames.length - 1} value={Math.min(step, frames.length - 1)} onChange={(e) => setStep(Number(e.target.value))} />
        </label>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        {SIDES.map((k, i) => (
          <section key={k} className="flex min-w-0 flex-col gap-2" aria-label={names[i]}>
            <div className="flex items-center gap-2 text-sm"><b className="truncate">{names[i]}</b><Link to={openCompared(rep, file, k)} className="text-xs">{t("people.open")}</Link>
              <Button className="ml-auto" variant={d.whole ? "primary" : undefined} disabled={busy} onClick={() => (d.whole ? save.mutate(k) : setMade(all(d, k)))}>{t(d.whole ? "settle.use" : "settle.all")}{d.whole && <kbd className="ml-1.5">{i + 1}</kbd>}</Button></div>
            {!("version" in d) ? <Tracks d={d} side={k} project={project} chosen={row ? row[k] ?? row[k === "first" ? "second" : "first"] : null} /> : <Picture d={d} side={k} project={project} frame={frame} chosen={row ? row[k] : null} />}
          </section>
        ))}
      </div>
      {failed != null && <ErrorBox error={failed} />}
    </div>
  );
}

const nameOf = (x: Drawn, p: Project) => (x.shape_type === "tag" && p.task !== "action" ? p.tags : p.labels).find((l) => l.id === x.label_id);
function describe(x: Drawn, p: Project, t: TFunction): string {
  const text = x.attributes.text as string | undefined, base = p.task === "action" ? 0 : 1; // as each labelling page counts them
  return [p.task === "action" && `#${x.track_id}`, nameOf(x, p)?.name ?? `#${x.label_id}`, text && `“${text}”`, x.shape_type === "tag" && x.geometry.length === 2 && t("settle.frames", { a: x.geometry[0] + base, b: x.geometry[1] + base })].filter(Boolean).join(" · ");
}

/** The segments of an action project: a line for each track, on the same scale on both sides. */
function Tracks({ d, side, project, chosen }: { d: ActionDifferences; side: "first" | "second"; project: Project; chosen: number | null }) {
  const everything = [...d.first.annotations, ...d.second.annotations];
  const row = everything.find((x) => x.id === chosen);
  const tracks = [...new Set(everything.map((x) => x.track_id ?? 0))].sort((a, b) => a - b);
  const hi = Math.max(1, ...everything.map((x) => x.geometry[1]));
  return (
    <div data-testid={`answer-${side}`}>
      <Timeline lo={0} hi={hi} frame={row?.geometry[0] ?? 0} onPick={() => {}} rows={tracks.map((id) => ({
        label: `#${id}`, bars: d[side].annotations.filter((x) => x.track_id === id).map((x) => ({ start: x.geometry[0], end: x.geometry[1], color: nameOf(x, project)?.color ?? "#888", text: nameOf(x, project)?.name ?? `#${x.label_id}` })),
      }))} />
    </div>
  );
}

/** The answer of one person: over the picture where that can be drawn, else in words. */
function Picture({ d, side, project, frame, chosen }: { d: Differences; side: "first" | "second"; project: Project; frame?: number; chosen: number | null }) {
  const { t } = useTranslation();
  const { item, annotations } = d[side];
  const pixels = d.task === "semantic_seg" || d.task === "panoptic" || (d.task === "vos" && frame != null);
  const video = item.kind === "video";
  const tags = annotations.filter((x) => x.shape_type === "tag" && !x.geometry.length);
  const at = annotations.find((x) => x.id === chosen) ?? annotations.find((x) => x.geometry.length === 2);
  const src = video && !d.whole && at ? ann.frameUrl(item.id, Math.round((at.geometry[0] + at.geometry[1]) / 2)) : video && frame != null ? ann.frameUrl(item.id, frame) : ann.imageUrl(item.id);
  const frames = new Set(annotations.map((x) => x.frame ?? 0)).size, objects = new Set(annotations.map((x) => x.track_id ?? x.label_id)).size;
  return (
    <figure className="m-0">
      <div className="relative overflow-hidden rounded-lg bg-inner">
        <img src={src} alt="" className="block w-full" />
        {pixels && <img src={ann.answerMaskUrl(item.id, video ? frame : undefined)} alt="" className="absolute inset-0 h-full w-full" style={{ mixBlendMode: "screen", opacity: 0.75, imageRendering: "pixelated" }} />}
        {!pixels && (!video || frame != null) && <Shapes item={item} shapes={video ? shapesAt(annotations, frame!).map((s) => s.ann) : annotations} project={project} chosen={chosen} />}
      </div>
      <figcaption className="mt-1.5 text-sm" data-testid={`answer-${side}`}>
        {tags.length > 0 ? tags.map((x) => nameOf(x, project)?.name ?? `#${x.label_id}`).join(", ")
          : d.whole && video ? t("settle.in_video", { frames, objects })
          : !annotations.length && !pixels ? <span className="text-muted">{t("people.nothing")}</span> : null}
      </figcaption>
    </figure>
  );
}

function Shapes({ item, shapes, project, chosen }: { item: Item; shapes: Ann[]; project: Project; chosen: number | null }) {
  const drawn = shapes.filter((x) => x.geometry.length >= 4);
  if (!drawn.length || !item.width) return null;
  return (
    <svg viewBox={`0 0 ${item.width} ${item.height}`} className="pointer-events-none absolute inset-0 h-full w-full">
      {drawn.map((x, n) => {
        const color = nameOf(x, project)?.color ?? "#ffffff", g = x.geometry;
        const points = x.shape_type === "polygon" ? g : x.shape_type === "rotated_box" ? rotatedCorners(g) : [g[0], g[1], g[0] + g[2], g[1], g[0] + g[2], g[1] + g[3], g[0], g[1] + g[3]];
        const k = (x.attributes.keypoints as number[] | undefined) ?? [];
        const pts = Array.from({ length: k.length / 3 }, (_, i) => k.slice(3 * i, 3 * i + 3));
        const edges = project.labels.find((l) => l.id === x.label_id)?.skeleton?.edges ?? [];
        return (
          <g key={x.id ?? `n${n}`} opacity={chosen == null || x.id === chosen ? 1 : 0.35} data-testid={x.id != null && x.id === chosen ? "chosen-shape" : undefined}>
            <polygon points={points.join(" ")} fill={color} fillOpacity={x.id === chosen ? 0.25 : 0.08} stroke={color} strokeWidth={x.id === chosen ? 3 : 1.5} vectorEffect="non-scaling-stroke" />
            {edges.map(([i, j], n) => (pts[i]?.[2] > 0 && pts[j]?.[2] > 0 ? <line key={n} x1={pts[i][0]} y1={pts[i][1]} x2={pts[j][0]} y2={pts[j][1]} stroke={color} strokeWidth={2} vectorEffect="non-scaling-stroke" /> : null))}
            {pts.map((p, n) => p[2] > 0 && <circle key={n} cx={p[0]} cy={p[1]} r={Math.max(item.width, item.height) / 150} fill={color} />)}
          </g>
        );
      })}
    </svg>
  );
}
