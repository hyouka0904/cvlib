import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Strip } from "../components/ItemStrip";
import { Choice, Layer, MAX_BRUSH, MaskStage, SHAPE_KEYS, SHAPES, typesText, useRegion } from "../components/MaskStage";
import { ItemPeople } from "../components/PeoplePanel";
import { Button, compactCls, ErrorBox, Loading, Tag } from "../components/ui";
import { ann, STATUS_TONE, type DatasetInfo, type Item, type ItemStatus } from "../lib/annotate";
import { adopt, inConflict, Superseded } from "../lib/conflict";
import { UNFINISHED, api } from "../lib/api";
import { fillChanges, fillRegion, histogram, maskRgba, UNLABELLED, type OverlapRule } from "../lib/semseg";
import { fmtTime } from "../lib/video";
import { nextOf, objectColor, objectList, spans } from "../lib/videomask";
import { OPACITY_KEY, pct, RULE_KEY } from "./MaskAnnotate";

type Tool = "fill" | "erase";
const TOOLS: readonly Tool[] = ["fill", "erase"];
const TOOL_KEYS: Record<Tool, string> = { fill: "f", erase: "e" };
const HISTORY = 30, MAX_OBJECTS = 254;
const DIRECTIONS = ["forward", "backward", "both"] as const;
type SaveState = "saved" | "dirty" | "saving" | "error";
type FrameState = "confirmed" | "propagated" | "";
interface Shown { frame: number; url: string; data: Uint8Array; state: FrameState }

/** Masks of objects in a video: draw them on one frame, let a model carry them through the video, correct frames and go on
 * from there. What a person draws or confirms is never overwritten by the model. */
export function VideoMaskAnnotate({ id, walk, dataset }: { id: number; walk?: string; dataset: DatasetInfo }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const data = useQuery({ queryKey: ["ann", "item", id, walk], queryFn: () => ann.item(id, walk, 0), staleTime: 0, gcTime: 0, refetchOnReconnect: false });
  const [item, setItem] = useState<Item | null>(null);
  const marks = useQuery({ queryKey: ["ann", "mask-frames", id], queryFn: () => ann.maskFrames(id), staleTime: 0 });
  const rows = useMemo(() => marks.data?.frames ?? [], [marks.data]);
  const [frame, setFrame] = useState(0);
  const [shown, setShown] = useState<Shown | null>(null);
  const [past, setPast] = useState<Uint8Array[]>([]);
  const [future, setFuture] = useState<Uint8Array[]>([]);
  const [save, setSave] = useState<SaveState>("saved");
  const [tool, setTool] = useState<Tool>("fill");
  const [object, setObject] = useState(1);
  const [rule, setRuleState] = useState<OverlapRule>(() => (localStorage.getItem(RULE_KEY) === "keep" ? "keep" : "overwrite"));
  const setRule = (v: OverlapRule) => { setRuleState(v); localStorage.setItem(RULE_KEY, v); };
  const [opacity, setOpacity] = useState(() => Number(localStorage.getItem(OPACITY_KEY) ?? 0.55));
  const [zoom, setZoom] = useState(1);
  const [strip, setStrip] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [message, setMessage] = useState("");
  const [loadError, setLoadError] = useState<unknown>(null);
  const [turn, setTurn] = useState(0); // load the frame again: the model or a review changed it

  const frames = Math.max(item?.frames ?? 0, 1);
  const size = useMemo(() => (item && item.width && item.height ? { w: item.width, h: item.height } : null), [item?.width, item?.height]); // eslint-disable-line react-hooks/exhaustive-deps
  const applyRef = useRef<(region: Uint8Array) => void>(() => {});
  const r = useRegion({ size, assist: (clicks, box) => ann.assist(id, clicks, box, frame), onStroke: (m) => applyRef.current(m), onMessage: setMessage });
  const { region, reset } = r;

  // ------------------------------------------------------------------ saving: a frame that was edited is confirmed
  // by video and frame: a frame whose save failed waits here while others are drawn on
  const unsaved = useRef(new Map<string, { id: number; frame: number; data: Uint8Array }>());
  const waiting = (f = frame) => unsaved.current.get(`${id}:${f}`);
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const current = useRef(id);
  const refresh = useCallback((of: number) => {
    void qc.invalidateQueries({ queryKey: ["ann", "mask-frames", of] });
    void qc.invalidateQueries({ queryKey: ["ann", "items"] });
    void qc.invalidateQueries({ queryKey: ["ann", "dataset"] });
  }, [qc]);
  const flush = useCallback((): Promise<boolean> => {
    const run = async () => {
      const jobs = [...unsaved.current];
      if (!jobs.length) return true;
      setSave("saving");
      const touched = new Set<number>();
      let lost = false;
      try {
        for (const [key, job] of jobs) {
          let next: Item;
          try { next = await ann.saveFrameMask(job.id, job.frame, job.data); } catch (e) {
            if (!(e instanceof Superseded)) throw e;
            unsaved.current.delete(key); // the frame is shown as the other person left it
            if (current.current === job.id) {
              setShown((s) => (s?.frame === job.frame ? null : s)); // not to be drawn on until theirs is loaded
              setTurn((n) => n + 1);
            }
            lost = true;
            continue;
          }
          if (unsaved.current.get(key) === job) unsaved.current.delete(key); // else it was drawn on again meanwhile
          touched.add(job.id);
          if (current.current === job.id) {
            setItem(next);
            setShown((s) => (s && s.frame === job.frame ? { ...s, state: "confirmed" } : s));
          }
        }
        setSave(unsaved.current.size ? "dirty" : "saved");
        return !lost;
      } catch (e) { // what is left is tried again with the next save
        setSave("error");
        setMessage(e instanceof Error ? e.message : String(e));
        return false;
      } finally {
        touched.forEach(refresh);
      }
    };
    const p = queue.current.then(run, run);
    queue.current = p.catch(() => undefined);
    return p;
  }, [refresh]);
  useEffect(() => {
    if (save !== "dirty") return;
    const h = window.setTimeout(() => void flush(), 1200);
    return () => window.clearTimeout(h);
  }, [save, shown, flush]);
  useEffect(() => () => { void flush(); }, [flush]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (unsaved.current.size) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  useEffect(() => { // another video
    if (!data.data) return;
    if (current.current !== data.data.item.id) void flush();
    current.current = data.data.item.id;
    setItem(data.data.item); setFrame(0); setShown(null); setSave(unsaved.current.size ? "dirty" : "saved"); setPlaying(false); setObject(1); setMessage("");
  }, [data.data]); // eslint-disable-line react-hooks/exhaustive-deps

  // the picture and the mask of a frame appear together
  useEffect(() => {
    if (!item || item.id !== id) return;
    let live = true;
    reset(); setPast([]); setFuture([]); setLoadError(null);
    const url = ann.frameUrl(item.id, frame);
    const picture = new Promise<void>((done) => { const img = new Image(); img.onload = img.onerror = () => done(); img.src = url; });
    queue.current.then(() => Promise.all([ann.frameMask(item.id, frame), picture])).then(([m]) => { // after the save of an edit on it
      const mine = waiting(frame); // not on the server yet
      if (!mine) adopt(item.id, m.version, frame);
      if (live) setShown({ frame, url, ...(mine ? { data: mine.data, state: "" as const } : m) });
    }).catch((e) => live && setLoadError(e));
    if (frame + 1 < frames) new Image().src = ann.frameUrl(item.id, frame + 1);
    return () => { live = false; };
  }, [item?.id, id, frame, turn]); // eslint-disable-line react-hooks/exhaustive-deps

  const seek = useCallback((f: number) => {
    void flush();
    setFrame(Math.min(Math.max(Math.round(f), 0), frames - 1));
  }, [flush, frames]);
  const step = (d: number) => { setPlaying(false); seek(frame + d); };
  useEffect(() => {
    if (!playing || shown?.frame !== frame) return;
    if (frame >= frames - 1) { setPlaying(false); return; }
    const h = window.setTimeout(() => setFrame(frame + 1), 1000 / (item?.fps || 25));
    return () => window.clearTimeout(h);
  }, [playing, shown, frame, frames, item?.fps]);

  const go = useCallback(async (target: number | null | undefined, statusChange?: ItemStatus) => {
    if (!(await flush())) return;
    if (statusChange) {
      try { await ann.setStatus([id], statusChange); } catch (e) { setMessage((e as Error).message); return; }
      setItem((it) => (it && it.id === id ? { ...it, status: statusChange } : it));
      refresh(id);
    }
    if (target != null) navigate(`/annotate/${target}${walk ? `?${walk}` : ""}`);
    else if (statusChange) setMessage(t("annotate.end"));
  }, [flush, id, navigate, refresh, walk, t]);

  // ------------------------------------------------------------------ editing
  const ready = shown && shown.frame === frame && size && shown.data.length === size.w * size.h ? shown : null;
  const put = (next: Uint8Array) => {
    if (!ready) return;
    setShown({ ...ready, data: next });
    unsaved.current.set(`${id}:${frame}`, { id, frame, data: next });
    setSave("dirty");
  };
  const edit = (next: Uint8Array) => {
    if (!ready) return;
    setPast((p) => [...p.slice(-(HISTORY - 1)), ready.data]); setFuture([]);
    put(next);
  };
  const undo = () => { if (ready && past.length) { setFuture((f) => [ready.data, ...f]); put(past[past.length - 1]); setPast((p) => p.slice(0, -1)); } };
  const redo = () => { if (ready && future.length) { setPast((p) => [...p, ready.data]); put(future[0]); setFuture((f) => f.slice(1)); } };
  const applyRegion = (m: Uint8Array) => {
    if (ready) edit(fillRegion(ready.data, m, tool === "fill" ? object : UNLABELLED, tool === "fill" ? rule : "overwrite"));
    reset();
  };
  applyRef.current = applyRegion;
  const changes = useMemo(() => (region && ready ? fillChanges(ready.data, region, tool === "fill" ? object : UNLABELLED, tool === "fill" ? rule : "overwrite") : null), [region, ready, tool, object, rule]);
  const changeCount = useMemo(() => (changes ? histogram(changes)[1] : 0), [changes]);
  const hist = useMemo(() => (ready ? histogram(ready.data) : null), [ready]);
  const objects = useMemo(() => objectList(marks.data?.objects ?? [], ready?.data ?? null, object), [marks.data, ready, object]);
  const colors = useMemo(() => new Map(objects.map((n) => [n, objectColor(n)])), [objects]);
  const rgba = useMemo(() => (ready ? maskRgba(ready.data, colors) : null), [ready, colors]);
  const preview = useMemo(() => (changes ? maskRgba(changes, new Map(), changes) : null), [changes]);
  const newObject = () => { const n = Math.max(0, ...objects) + 1; if (n <= MAX_OBJECTS) { setObject(n); setTool("fill"); } };
  const pickAt = (x: number, y: number) => { const v = ready && size ? ready.data[Math.min(size.h - 1, Math.floor(y)) * size.w + Math.min(size.w - 1, Math.floor(x))] : 0; if (v) { setObject(v); setTool("fill"); } };

  const at = useRef(frame);
  at.current = frame;
  /** Keep the mask of this frame as it is: it is no longer the model's guess. */
  const confirm = async (advance = false) => {
    if (!ready) return;
    // going on (Enter) says nothing about a frame without a mask; that no object is visible there is said with C
    const nothing = advance && !ready.state && !waiting();
    if (!nothing && (ready.state !== "confirmed" || waiting())) { unsaved.current.set(`${id}:${frame}`, { id, frame, data: ready.data }); if (!(await flush())) return; }
    if (advance && at.current === frame) seek(nextOf(rows, "propagated", frame) ?? frame + 1);
  };
  const review = useMutation({
    mutationFn: async (body: { accept: boolean; start?: number; end?: number }) => { if (!(await flush())) throw new Error(t("annotate.error")); return ann.resolveFrames(id, body); },
    onSuccess: () => { refresh(id); setTurn((n) => n + 1); },
    onError: (e) => setMessage(e.message),
  });
  const clearFrame = useMutation({
    mutationFn: async () => { unsaved.current.delete(`${id}:${frame}`); await queue.current; return ann.deleteFrameMask(id, frame); },
    onSuccess: (it) => { setItem(it); setSave("saved"); refresh(id); setTurn((n) => n + 1); },
    onError: (e) => setMessage(e.message),
  });

  // ------------------------------------------------------------------ propagation
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes });
  const trained = useQuery({ queryKey: ["jobs", "trained"], queryFn: () => api.jobs({ status: ["done"], limit: 100 }) });
  const taskOf = new Map((recipes.data ?? []).map((x) => [x.id, x.task]));
  const models = (trained.data?.jobs ?? []).filter((j) => j.kind === "train" && j.recipe_id && taskOf.get(j.recipe_id) === "vos");
  const [model, setModel] = useState("");
  const [direction, setDirection] = useState<(typeof DIRECTIONS)[number]>("forward");
  const [jobId, setJobId] = useState<number | null>(null);
  useEffect(() => { setJobId(null); }, [id]);
  const job = useQuery({
    queryKey: ["job", jobId, "propagate"], queryFn: () => api.job(jobId!), enabled: jobId != null,
    refetchInterval: (q) => (q.state.data && !UNFINISHED.includes(q.state.data.status) ? false : 1000),
  });
  const running = job.data && UNFINISHED.includes(job.data.status);
  const progress = job.data?.latest?.progress;
  useEffect(() => { // new masks arrive while the job runs
    if (jobId == null) return;
    void qc.invalidateQueries({ queryKey: ["ann", "mask-frames", id] });
  }, [jobId, progress, job.data?.status, id, qc]);
  const arrived = rows.find((f) => f.frame === frame);
  useEffect(() => { // the open frame got a mask, and nobody drew on it
    if (jobId != null && ready && !waiting() && !region && !r.path && !r.busy && !r.points.length && !r.clicks.length && ready.state !== "confirmed" && arrived?.state === "propagated") setTurn((n) => n + 1);
  }, [marks.dataUpdatedAt]); // eslint-disable-line react-hooks/exhaustive-deps
  const propagate = useMutation({
    mutationFn: async () => {
      if (!(await flush())) throw new Error(t("annotate.error"));
      return ann.prelabel(dataset.id, { item_id: id, frame, direction, ...(model ? { job_id: Number(model) } : {}) });
    },
    onSuccess: (j) => { setJobId(j.id); void qc.invalidateQueries({ queryKey: ["jobs"] }); },
  });
  const canPropagate = !!ready && (ready.state === "confirmed" || save !== "saved") && !!hist && hist[0] < ready.data.length;

  // ------------------------------------------------------------------ keys
  const next = data.data?.next, prev = data.data?.prev;
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e) => {
    if (typesText(e.target) || inConflict()) return;
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); redo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "s") { e.preventDefault(); void flush(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Enter") {
      e.preventDefault();
      if (region) applyRegion(region); else if (!r.key(e)) void confirm(true);
      return;
    }
    if (r.key(e)) return;
    if (e.key === " ") { e.preventDefault(); void flush(); setPlaying((v) => !v); return; }
    if (k === "," || k === "." || e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); step((k === "," || e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1)); return; }
    if (e.key === "Home" || e.key === "End") { e.preventDefault(); setPlaying(false); seek(e.key === "Home" ? 0 : frames - 1); return; }
    if (/^[1-9]$/.test(e.key) && objects.includes(Number(e.key))) { setObject(Number(e.key)); setTool("fill"); return; }
    const tk = TOOLS.find((x) => TOOL_KEYS[x] === k);
    if (tk) setTool(tk);
    else if (k === "n") newObject();
    else if (k === "c") void confirm();
  };
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyRef.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);
  const g = t("annotate.title");
  const commands: PaletteItem[] = [
    { id: "vm:done", group: g, label: t("annotate.mark_done"), run: () => void go(next, "done") },
    { id: "vm:confirm", group: g, label: t("vmask.confirm_all"), run: () => review.mutate({ accept: true }) },
    { id: "vm:back", group: g, label: t("annotate.back"), run: () => void flush().then(() => navigate(`/data/${dataset.id}`)) },
  ];
  usePageCommands("annotate", commands);

  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (!item) return <div className="p-6"><Loading /></div>;
  const total = size ? size.w * size.h : 1;
  const color = tool === "erase" ? "#ff5b5b" : objectColor(object);
  const nConfirmed = rows.filter((f) => f.state === "confirmed").length, nGuess = rows.length - nConfirmed;
  const last = Math.max(frames - 1, 1);
  const btn = clsx(compactCls, "h-8 w-9 px-0");
  const head = "mt-0 mb-2 flex items-center text-xs font-semibold tracking-wide text-muted uppercase";

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={`/data/${dataset.id}`} onClick={() => void flush()} className="shrink-0 text-sm no-underline">← {dataset.name}</Link>
        <span className="min-w-0 truncate text-sm" title={item.path}>{item.name}</span>
        <Tag tone={STATUS_TONE[item.status]}>{t(`data.s_${item.status}`)}</Tag>
        <ItemPeople item={item} />
        <span className={clsx("text-xs", save === "error" ? "text-red" : "text-muted")} role="status" data-testid="mask-save">{t(`annotate.${save}`)}</span>
        <div className="flex-1" />
        <Choice label={t("mask.shape")} value={r.shape} options={SHAPES} onChange={r.setShape} text={(x) => t(`mask.shape_${x}`)} title={(x) => `${t(`mask.shape_${x}_hint`)} (${SHAPE_KEYS[x].toUpperCase()})`} />
        <Choice label={t("annotate.tool")} value={tool} options={TOOLS} onChange={setTool} text={(x) => t(`mask.tool_${x}`)} title={(x) => TOOL_KEYS[x].toUpperCase()} />
        <button type="button" onClick={undo} disabled={!past.length} title="Ctrl+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!future.length} title="Ctrl+Shift+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.redo")}</button>
        <button type="button" onClick={() => void go(prev)} disabled={!prev} aria-label={t("annotate.prev")} className={clsx(compactCls, "w-9 disabled:opacity-40")}>‹</button>
        <button type="button" onClick={() => void go(next)} disabled={!next} aria-label={t("annotate.next")} className={clsx(compactCls, "w-9 disabled:opacity-40")}>›</button>
        <button type="button" onClick={() => void go(next, "done")} className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("vmask.video_done")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        {strip && <Strip datasetId={item.dataset_id} walk={walk} current={item.id} onPick={(target) => void go(target)} />}
        <div className="flex min-w-0 flex-1 flex-col">
          {item.kind !== "video" || !size || loadError || !shown ? (
            <div className="min-h-0 flex-1 p-6">{item.kind !== "video" ? <p className="text-sm text-muted">{t("vmask.not_video")}</p> : loadError ? <ErrorBox error={loadError} onRetry={() => setTurn((n) => n + 1)} /> : !size ? <p className="text-sm text-muted">{t("mask.no_size", { name: item.name })}</p> : <Loading />}</div>
          ) : (
            <MaskStage r={r} size={size} src={shown.url} alt={`${item.name} ${shown.frame + 1}`} zoom={zoom} color={color} canStart={() => { setPlaying(false); return !!ready && !playing; }} onPick={pickAt}
              footer={<>
                {r.busy && <p role="status" className="sticky bottom-3 left-3 z-10 mx-3 my-0 w-fit rounded-lg border border-line2 bg-panel/95 px-3 py-2 text-sm">{t("mask.smart_busy")}</p>}
                {region && !r.busy && (
                  <div role="dialog" aria-label={t("mask.preview")} className="sticky bottom-3 left-3 z-10 mx-3 flex w-fit items-center gap-3 rounded-lg border border-line2 bg-panel/95 px-3 py-2 text-sm shadow-lg" data-testid="mask-preview">
                    <span>{t(`mask.preview_${tool}`, { count: changeCount, name: t("vmask.object", { id: object }) })}</span>
                    <Button variant="primary" onClick={() => applyRegion(region)} disabled={!changeCount}>{t("mask.apply")}</Button>
                    <Button variant="ghost" onClick={reset}>{t("common.cancel")}</Button>
                  </div>
                )}
              </>}>
              <Layer rgba={rgba} size={size} testId="mask-label" style={{ opacity }} />
              <Layer rgba={preview} size={size} style={{ opacity: 0.7 }} />
            </MaskStage>
          )}
          <div className="flex shrink-0 flex-col gap-1.5 border-t border-line bg-panel px-3 py-2" aria-label={t("annotate.timeline")}>
            <div className="flex items-center gap-1.5">
              <button type="button" onClick={() => { const f = nextOf(rows, "confirmed", frame, -1); if (f != null) { setPlaying(false); seek(f); } }} aria-label={t("vmask.prev_confirmed")} title={t("vmask.prev_confirmed")} className={btn}>⏮</button>
              <button type="button" onClick={() => step(-1)} title=", / ←" aria-label={t("annotate.prev_frame")} className={btn}>‹</button>
              <button type="button" onClick={() => { void flush(); setPlaying((v) => !v); }} title={t("vmask.space")} aria-label={playing ? t("annotate.pause") : t("annotate.play")} className={clsx(btn, "w-11 border-accent text-accent")}>{playing ? "❚❚" : "▶"}</button>
              <button type="button" onClick={() => step(1)} title=". / →" aria-label={t("annotate.next_frame")} className={btn}>›</button>
              <button type="button" onClick={() => { const f = nextOf(rows, "confirmed", frame); if (f != null) { setPlaying(false); seek(f); } }} aria-label={t("vmask.next_confirmed")} title={t("vmask.next_confirmed")} className={btn}>⏭</button>
              <input type="range" min={0} max={last} value={frame} onChange={(e) => { setPlaying(false); seek(Number(e.target.value)); }} aria-label={t("annotate.frame")} className="mx-2 min-w-0 flex-1 accent-[var(--accent)]" />
              <span className="num w-40 shrink-0 text-right text-xs text-muted">{t("annotate.frame")} {frame + 1} / {frames} · {fmtTime(frame, item.fps)}</span>
            </div>
            <div className="relative h-4 cursor-pointer rounded bg-inner" role="presentation" data-testid="mask-lane"
              onClick={(e) => { const b = e.currentTarget.getBoundingClientRect(); setPlaying(false); seek(((e.clientX - b.left) / b.width) * last); }}>
              {spans(rows).map((x) => (
                <div key={x.from} data-testid={`span-${x.state}`} className={clsx("absolute rounded-sm", x.state === "confirmed" ? "top-0.5 h-3 min-w-1 bg-accent" : "top-1 h-2 min-w-px bg-blue/50")} style={{ left: `${(x.from / frames) * 100}%`, width: `${((x.to - x.from + 1) / frames) * 100}%` }} />
              ))}
              <div className="pointer-events-none absolute -top-0.5 h-5 w-0.5 bg-text" style={{ left: `${((frame + 0.5) / frames) * 100}%` }} />
            </div>
          </div>
        </div>
        <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel text-sm">
          <section className="border-b border-line p-3">
            <h3 className={head}>{t("vmask.objects")}</h3>
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0" role="radiogroup" aria-label={t("vmask.objects")}>
              {objects.map((n) => (
                <li key={n} className="flex items-center">
                  <button type="button" role="radio" aria-checked={object === n} onClick={() => { setObject(n); setTool("fill"); }} className={clsx("flex h-8 min-w-0 flex-1 items-center gap-2 rounded-md px-2 text-left", object === n ? "bg-hover" : "hover:bg-hover/60")}>
                    <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: objectColor(n) }} />
                    <span className="truncate">{t("vmask.object", { id: n })}</span>
                    <span className="num ml-auto text-xs text-muted">{hist?.[n] ? pct(hist[n], total) : "—"}</span>
                  </button>
                  <button type="button" disabled={!hist?.[n]} onClick={() => ready && edit(ready.data.map((v) => (v === n ? UNLABELLED : v)))} aria-label={t("vmask.remove_here", { id: n })} title={t("vmask.remove_here", { id: n })} className="h-7 w-6 shrink-0 rounded text-xs text-red hover:bg-hover disabled:opacity-30">✕</button>
                </li>
              ))}
            </ul>
            <button type="button" onClick={newObject} className="mt-1 h-8 w-full rounded-md border border-line2 px-2 text-left text-[13px] hover:bg-hover">+ {t("vmask.new_object")} (N)</button>
          </section>
          <section className="border-b border-line p-3">
            <h3 className={head}>{t("vmask.this_frame")}<span className={clsx("ml-auto normal-case", ready?.state === "confirmed" ? "text-accent" : ready?.state ? "text-blue" : "text-muted")} data-testid="frame-state">{ready ? t(`vmask.state_${ready.state || "empty"}`) : "…"}</span></h3>
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => void confirm()} disabled={!ready || ready.state === "confirmed"}>{t(ready && hist?.[0] === ready.data.length ? "vmask.confirm_empty" : "vmask.confirm")} (C)</Button>
              <Button variant="ghost" onClick={() => clearFrame.mutate()} disabled={!ready?.state && save === "saved"}>{t("vmask.clear")}</Button>
            </div>
            <p className="mt-2 mb-0 text-xs text-muted">{t("vmask.confirm_hint")}</p>
          </section>
          <section className="border-b border-line p-3" data-testid="propagate">
            <h3 className={head}>{t("vmask.propagate")}</h3>
            <div className="flex flex-col gap-2">
              <div role="radiogroup" aria-label={t("vmask.direction")} className="flex overflow-hidden rounded-lg border border-line2">
                {DIRECTIONS.map((d) => <button key={d} type="button" role="radio" aria-checked={direction === d} onClick={() => setDirection(d)} className={clsx("h-8 flex-1 text-xs", direction === d ? "bg-hover text-text" : "text-muted hover:text-text")}>{t(`vmask.dir_${d}`)}</button>)}
              </div>
              <select value={model} onChange={(e) => setModel(e.target.value)} aria-label={t("vmask.model")} className={clsx(compactCls, "h-8 w-full text-xs")}>
                <option value="">{t("vmask.published")}</option>
                {models.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}
              </select>
              <Button variant="primary" onClick={() => propagate.mutate()} disabled={!canPropagate || propagate.isPending || !!running}>{t("vmask.propagate_from", { frame: frame + 1 })}</Button>
              {!canPropagate && !running && <p className="m-0 text-xs text-muted">{t("vmask.need_frame")}</p>}
              {job.data && (
                <p role="status" className={clsx("m-0 text-xs", job.data.status === "failed" ? "text-red" : "text-muted")} data-testid="propagate-state">
                  {t(`vmask.job_${running ? (job.data.status === "running" ? "running" : "queued") : job.data.status === "done" ? "done" : "failed"}`, { pct: Math.round((progress ?? 0) * 100) })} <Link to={`/experiments/${job.data.id}`}>#{job.data.id}</Link>
                </p>
              )}
              {propagate.error && <ErrorBox error={propagate.error} />}
            </div>
            <p className="mt-2 mb-0 text-xs text-muted">{t("vmask.propagate_hint")}</p>
          </section>
          <section className="border-b border-line p-3">
            <h3 className={head}>{t("vmask.frames")}</h3>
            <p className="m-0 mb-2 text-[13px]"><span className="text-accent" data-testid="n-confirmed">{t("vmask.n_confirmed", { count: nConfirmed })}</span> · <span className="text-blue" data-testid="n-propagated">{t("vmask.n_propagated", { count: nGuess })}</span></p>
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => review.mutate({ accept: true })} disabled={!nGuess || !!running || review.isPending}>{t("vmask.confirm_all")}</Button>
              <Button variant="ghost" onClick={() => review.mutate({ accept: false })} disabled={!nGuess || !!running || review.isPending}>{t("vmask.discard_all")}</Button>
            </div>
            <p className="mt-2 mb-0 text-xs text-muted">{t("vmask.frames_hint")}</p>
          </section>
          <section className="p-3">
            <h3 className={head}>{t("mask.view")}</h3>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.opacity")}<input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => { setOpacity(Number(e.target.value)); localStorage.setItem(OPACITY_KEY, e.target.value); }} aria-label={t("mask.opacity")} className="min-w-0 flex-1" /></label>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.zoom")}<input type="range" min={1} max={8} step={0.25} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} aria-label={t("mask.zoom")} className="min-w-0 flex-1" /></label>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.brush_size")}<input type="range" min={1} max={MAX_BRUSH} value={r.brush} onChange={(e) => r.setBrush(Number(e.target.value))} aria-label={t("mask.brush_size")} className="min-w-0 flex-1" /><span className="num w-8 text-right text-xs text-muted">{r.brush}</span></label>
            <label className="mb-2 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={rule === "keep"} onChange={(e) => setRule(e.target.checked ? "keep" : "overwrite")} />{t("vmask.keep_others")}</label>
            <label className="flex items-center gap-2 text-[13px]"><input type="checkbox" checked={strip} onChange={(e) => setStrip(e.target.checked)} />{t("annotate.toggle_strip")}</label>
            <p className="mt-3 mb-0 text-xs leading-relaxed text-muted">{t(`mask.keys_${r.shape}`)} {t("vmask.keys")}</p>
            {message && <p role="status" className="mt-2 mb-0 text-xs text-gold">{message}</p>}
          </section>
        </aside>
      </div>
    </div>
  );
}
