import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Strip } from "../components/ItemStrip";
import { Choice, Layer, MAX_BRUSH, MaskStage, SHAPE_KEYS, SHAPES, typesText, useRegion, type Size } from "../components/MaskStage";
import { ItemPeople } from "../components/PeoplePanel";
import { Button, ErrorBox, Loading, Tag } from "../components/ui";
import { ann, STATUS_TONE, type DatasetInfo, type Item, type ItemStatus } from "../lib/annotate";
import { adopt, inConflict, loadTheirs, Superseded } from "../lib/conflict";
import { classPixels, isStuff, mergeStuff, segmentColor, targetSegment, type SegmentTable } from "../lib/segments";
import {
  acceptPending, fillChanges, fillRegion, histogram, maskRgba, proposeRegion, rejectPending, UNLABELLED, visiblePending,
  type OverlapRule,
} from "../lib/semseg";

/** What happens to the region: fill with the chosen class, erase back to unlabelled, accept or reject model pixels inside. */
export type MaskTool = "fill" | "erase" | "accept" | "reject";
const TOOLS: MaskTool[] = ["fill", "erase", "accept", "reject"];
const TOOL_KEYS: Record<MaskTool, string> = { fill: "f", erase: "e", accept: "a", reject: "x" };
const HISTORY = 30;

interface Layers { label: Uint8Array; pending: Uint8Array; table: SegmentTable } // table: the class of every value in the masks
type SaveState = "saved" | "dirty" | "saving" | "error";

export const RULE_KEY = "cvlib.mask.rule", OPACITY_KEY = "cvlib.mask.opacity";

/** The pixel annotator. In a semantic segmentation project a pixel has a class; in a panoptic project it belongs to a segment,
 * and the segment has a class: a stuff class is one segment per image, every object of a thing class its own. */
export function MaskAnnotate({ id, walk, dataset }: { id: number; walk?: string; dataset: DatasetInfo }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const classes = dataset.project.labels;
  const panoptic = dataset.project.task === "panoptic";
  const byId = useMemo(() => new Map(classes.map((c) => [c.id, c])), [classes]);
  const classTable = useMemo<SegmentTable>(() => Object.fromEntries(classes.map((c) => [c.id, c.id])), [classes]); // semantic: a value is its class

  const data = useQuery({ queryKey: ["ann", "item", id, walk], queryFn: () => ann.item(id, walk), staleTime: 0, gcTime: 0, refetchOnReconnect: false });
  const [item, setItem] = useState<Item | null>(null);
  const [size, setSize] = useState<Size | null>(null);
  const [layers, setLayers] = useState<Layers | null>(null);
  const [past, setPast] = useState<Layers[]>([]);
  const [future, setFuture] = useState<Layers[]>([]);
  const [dirty, setDirty] = useState({ label: false, pending: false });
  const [save, setSave] = useState<SaveState>("saved");
  const [loadError, setLoadError] = useState<unknown>(null);
  const [tool, setTool] = useState<MaskTool>("fill");
  const [current, setCurrent] = useState<number | null>(classes[0]?.id ?? null);
  const [rule, setRuleState] = useState<OverlapRule>(() => (localStorage.getItem(RULE_KEY) === "keep" ? "keep" : "overwrite"));
  const [opacity, setOpacityState] = useState(() => Number(localStorage.getItem(OPACITY_KEY) ?? 0.55));
  const [showPending, setShowPending] = useState(true);
  const [object, setObject] = useState<number | null>(null); // panoptic: the object that takes new pixels; null: a new one
  const [zoom, setZoom] = useState(1);
  const [message, setMessage] = useState("");
  const [strip, setStrip] = useState(true);
  const setRule = (r: OverlapRule) => { setRuleState(r); localStorage.setItem(RULE_KEY, r); };
  const setOpacity = (v: number) => { setOpacityState(v); localStorage.setItem(OPACITY_KEY, String(v)); };

  const applyRef = useRef<(region: Uint8Array) => void>(() => {});
  const r = useRegion({ size, assist: (clicks, box) => ann.assist(item!.id, clicks, box), onStroke: (m) => applyRef.current(m), onMessage: setMessage });
  const { region, reset: resetShape, shape } = r;
  const pickClass = (c: number) => { setCurrent(c); setObject(null); setTool("fill"); };

  const latest = useRef({ layers, dirty, item });
  latest.current = { layers, dirty, item };

  /** Save what changed; ``statusChange`` also sets the image status (done, reviewed...). Saves run one at a time,
   * in order (the server never gets an older mask after a newer one), and each saves the layers as they were when
   * it was asked for; an edit made while it runs stays unsaved and is saved next. */
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const old = useRef(0); // how often the labels of somebody else took the place of ours
  const [again, setAgain] = useState(0); // loaded a second time, with the labels of somebody else
  const reload = useRef<() => Promise<unknown>>(data.refetch);
  reload.current = data.refetch;
  const flush = useCallback((statusChange?: ItemStatus): Promise<boolean> => {
    const snap = latest.current, made = old.current;
    const run = async (): Promise<boolean> => {
      if (made !== old.current && snap.item?.id === latest.current.item?.id) return false;
      const { layers: l, dirty: d, item: it } = snap;
      if (!l || !it || (!d.label && !d.pending && !statusChange)) return true;
      if (latest.current.item?.id === it.id) setSave("saving");
      try {
        let next = it;
        if (panoptic) next = await ann.saveSegments(it.id, l.label, l.pending, l.table, statusChange);
        else {
          if (d.pending) await ann.saveMask(it.id, l.pending, "pending");
          if (d.label || statusChange) next = await ann.saveMask(it.id, l.label, "label", statusChange ?? (it.status === "unlabeled" ? "in_progress" : undefined));
        }
        if (latest.current.item?.id === it.id) {
          setItem(next);
          if (latest.current.layers === l) { setDirty({ label: false, pending: false }); setSave("saved"); } else setSave("dirty");
        }
        void qc.invalidateQueries({ queryKey: ["ann", "items"] });
        void qc.invalidateQueries({ queryKey: ["ann", "dataset"] });
        return true;
      } catch (e) {
        if (e instanceof Superseded) {
          old.current += 1; // saves asked for meanwhile were made on the old version too
          if (latest.current.item?.id === it.id) await loadTheirs(async () => { await reload.current(); flushSync(() => setAgain((n) => n + 1)); });
          return false;
        }
        if (latest.current.item?.id === it.id) setSave("error");
        setMessage(e instanceof Error ? e.message : String(e));
        return false;
      }
    };
    const p = queue.current.then(run, run);
    queue.current = p.catch(() => undefined);
    return p;
  }, [qc, panoptic]);

  // load both layers of the image (a fresh image: zeros, nothing labelled)
  useEffect(() => {
    if (!data.data) return;
    let live = true;
    const it = data.data.item;
    adopt(it.id, data.data.version);
    // another image opened without go() (browser back / forward): save the edits of the one it replaces
    if (latest.current.item && latest.current.item.id !== it.id) void flush();
    latest.current = { layers: null, dirty: { label: false, pending: false }, item: it }; // before that save runs
    setItem(it);
    setLayers(null); setPast([]); setFuture([]); resetShape(); setObject(null); setDirty({ label: false, pending: false }); setSave("saved");
    setLoadError(null);
    if (it.kind === "video") return;
    const table = panoptic ? Object.fromEntries(data.data.annotations.filter((a) => a.shape_type === "mask").map((a) => [a.geometry[0], a.label_id])) : classTable;
    Promise.all([ann.mask(it.id, "label"), ann.mask(it.id, "pending")]).then(([l, p]) => {
      if (!live) return;
      if (!l.width || !l.height) throw new Error(t("mask.no_size", { name: it.name })); // the file cannot be read
      setSize({ w: l.width, h: l.height });
      setLayers({ label: l.data, pending: p.data, table });
    }).catch((e) => live && setLoadError(e));
    return () => { live = false; };
  }, [data.data, again]); // eslint-disable-line react-hooks/exhaustive-deps

  // autosave a moment after the last edit, and when leaving the page
  useEffect(() => {
    if (!dirty.label && !dirty.pending) return;
    const h = window.setTimeout(() => void flush(), 1500);
    return () => window.clearTimeout(h);
  }, [dirty, layers, flush]);
  useEffect(() => () => { void flush(); }, [flush]);
  useEffect(() => { // closing the tab cannot wait for a save: ask first while edits are unsaved
    const warn = (e: BeforeUnloadEvent) => { if (latest.current.dirty.label || latest.current.dirty.pending) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  const go = useCallback(async (target: number | null | undefined, statusChange?: ItemStatus) => {
    if (statusChange && !latest.current.layers) return; // still loading: moving on now would not set the status
    const ok = await flush(statusChange);
    if (!ok) return;
    if (target != null) navigate(`/annotate/${target}${walk ? `?${walk}` : ""}`);
    else if (statusChange) setMessage(t("annotate.end"));
  }, [flush, navigate, walk, t]);

  const edit = useCallback((next: Layers, what: { label?: boolean; pending?: boolean }) => {
    setLayers((cur) => {
      if (cur) setPast((p) => [...p.slice(-(HISTORY - 1)), cur]);
      return next;
    });
    setFuture([]);
    setDirty((d) => ({ label: d.label || !!what.label, pending: d.pending || !!what.pending }));
    setSave("dirty");
  }, []);
  const undo = () => {
    if (!layers || !past.length) return;
    setFuture((f) => [layers, ...f]); setLayers(past[past.length - 1]); setPast((p) => p.slice(0, -1));
    setDirty({ label: true, pending: true }); setSave("dirty");
  };
  const redo = () => {
    if (!layers || !future.length) return;
    setPast((p) => [...p, layers]); setLayers(future[0]); setFuture((f) => f.slice(1));
    setDirty({ label: true, pending: true }); setSave("dirty");
  };

  // the value that new pixels get: the class, or the segment of a panoptic image
  const value = useMemo(() => {
    const c = current == null ? undefined : byId.get(current);
    if (!layers || !c) return null;
    return panoptic ? targetSegment(layers.label, layers.pending, layers.table, c, object) : c.id;
  }, [layers, current, byId, panoptic, object]);
  // what applying the tool to the selection would change (the preview)
  const changes = useMemo(() => {
    if (!region || !layers) return null;
    if (tool === "fill") return value == null ? null : fillChanges(layers.label, region, value, rule);
    if (tool === "erase") return fillChanges(layers.label, region, UNLABELLED, "overwrite");
    const vis = visiblePending(layers.label, layers.pending);
    return region.map((v, i) => (v && vis[i] ? 1 : 0));
  }, [region, layers, tool, value, rule]);
  const changeCount = useMemo(() => (changes ? histogram(changes)[1] : 0), [changes]);

  /** The values whose class is still in the project: predictions of others are dropped when accepted. */
  const known = (table: SegmentTable) => Object.entries(table).filter(([, c]) => byId.has(c)).map(([k]) => Number(k));
  const accepted = (l: Layers, where: Uint8Array | null): Layers => {
    const next = acceptPending(l.label, l.pending, where, known(l.table));
    return { ...l, ...next, label: panoptic ? mergeStuff(next.label, l.table, classes) : next.label };
  };
  const applyRegion = (region: Uint8Array) => {
    if (!layers) return;
    if (tool === "fill" && current != null) {
      if (value == null) { setMessage(t("mask.full")); return; }
      edit({ ...layers, label: fillRegion(layers.label, region, value, rule), table: { ...layers.table, [value]: current } }, { label: true });
      // strokes go on with the same object; the next polygon or click is another one
      if (panoptic && shape === "brush" && !isStuff(byId.get(current))) setObject(value);
    } else if (tool === "erase") edit({ ...layers, label: fillRegion(layers.label, region, UNLABELLED, "overwrite") }, { label: true });
    else if (tool === "accept") edit(accepted(layers, region), { label: true, pending: true });
    else if (tool === "reject") edit({ ...layers, pending: rejectPending(layers.pending, region) }, { pending: true });
    resetShape();
  };
  applyRef.current = applyRegion;
  const apply = () => { if (region) applyRegion(region); };
  /** Keep a smart selection as a prediction: a person accepts or rejects it later, like a model's. */
  const propose = () => {
    if (!region || !layers || current == null || value == null) return;
    edit({ ...layers, pending: proposeRegion(layers.label, layers.pending, region, value), table: { ...layers.table, [value]: current } }, { pending: true });
    resetShape();
  };

  const acceptAll = () => layers && edit(accepted(layers, null), { label: true, pending: true });
  const rejectAll = () => layers && edit({ ...layers, pending: rejectPending(layers.pending) }, { pending: true });
  const fillRest = () => {
    if (!layers || current == null || value == null) return;
    edit({ ...layers, label: fillRegion(layers.label, new Uint8Array(layers.label.length).fill(1), value, "keep"), table: { ...layers.table, [value]: current } }, { label: true });
  };
  const clearAll = () => layers && edit({ ...layers, label: new Uint8Array(layers.label.length) }, { label: true });

  // ------------------------------------------------------------------ objects of a panoptic image
  const pickObject = (k: number) => {
    if (!layers || !byId.has(layers.table[k])) return;
    setCurrent(layers.table[k]); setObject(k); setTool("fill");
  };
  const pickAt = (x: number, y: number) => {
    if (!layers || !size) return;
    const k = layers.label[Math.min(size.h - 1, Math.floor(y)) * size.w + Math.min(size.w - 1, Math.floor(x))];
    if (k) pickObject(k);
  };
  const removeObject = (k: number) => {
    if (layers) edit({ ...layers, label: layers.label.map((v) => (v === k ? UNLABELLED : v)) }, { label: true });
    setObject(null);
  };
  const relabelObject = (k: number, c: number) => {
    if (!layers) return;
    const table = { ...layers.table, [k]: c };
    edit({ ...layers, table, label: mergeStuff(layers.label, table, classes) }, { label: true });
    setCurrent(c); setObject(isStuff(byId.get(c)) ? null : k);
  };

  // ------------------------------------------------------------------ keys
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e: KeyboardEvent) => {
    if (inConflict()) return;
    if (typesText(e.target)) return;
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); redo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "s") { e.preventDefault(); void flush(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Enter") {
      e.preventDefault();
      if (region) apply();
      else if (!r.key(e)) void go(data.data?.next, e.shiftKey ? "reviewed" : "done");
      return;
    }
    if (r.key(e)) return;
    if (/^[1-9]$/.test(e.key) && classes[Number(e.key) - 1]) { pickClass(classes[Number(e.key) - 1].id); return; }
    if (panoptic && k === "n") { setObject(null); setTool("fill"); return; }
    const toolByKey = TOOLS.find((x) => TOOL_KEYS[x] === k);
    if (toolByKey && !e.shiftKey) { setTool(toolByKey); return; }
    if (k === "h") setShowPending((v) => !v);
    else if (k === "d" || e.key === "ArrowRight") void go(data.data?.next);
    else if (k === "s" || e.key === "ArrowLeft") void go(data.data?.prev);
  };
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyRef.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);

  const g = t("annotate.title");
  const commands: PaletteItem[] = [
    { id: "mk:done", group: g, label: t("annotate.mark_done"), hint: "Enter", run: () => void go(data.data?.next, "done") },
    { id: "mk:accept", group: g, label: t("mask.accept_all"), run: acceptAll },
    { id: "mk:reject", group: g, label: t("mask.reject_all"), run: rejectAll },
    { id: "mk:clear", group: g, label: t("mask.clear_all"), run: clearAll },
    { id: "mk:back", group: g, label: t("annotate.back"), run: () => void flush().then(() => navigate(`/data/${dataset.id}`)) },
  ];
  usePageCommands("annotate", commands);

  // counted per edit, not per render: every mouse move renders, and an image has millions of pixels
  const hist = useMemo(() => (layers ? histogram(layers.label) : null), [layers]);
  const visible = useMemo(() => (layers ? visiblePending(layers.label, layers.pending) : null), [layers]);
  const pendingHist = useMemo(() => (visible ? histogram(visible) : null), [visible]);
  const perClass = useMemo(() => (hist && layers ? classPixels(hist, layers.table) : null), [hist, layers]);
  const unknown = useMemo(() => {
    const out: number[] = [];
    if (hist && layers) for (let k = 1; k < 256; k++) if (hist[k] && !byId.has(layers.table[k])) out.push(k);
    return out;
  }, [hist, layers, byId]);
  const colors = useMemo(() => new Map(Object.entries(layers?.table ?? {}).filter(([, c]) => byId.has(c))
    .map(([k, c]) => [Number(k), panoptic ? segmentColor(Number(k), byId.get(c)) : byId.get(c)!.color])), [layers?.table, byId, panoptic]);
  const labelRgba = useMemo(() => (layers ? maskRgba(layers.label, colors) : null), [layers, colors]);
  const pendingRgba = useMemo(() => (visible ? maskRgba(visible, colors) : null), [visible, colors]);
  const previewRgba = useMemo(() => (changes ? maskRgba(changes, new Map(), changes) : null), [changes]);
  const objects = useMemo(() => {
    const out: number[] = [];
    if (panoptic && hist) for (let k = 1; k < 256; k++) if (hist[k]) out.push(k);
    return out;
  }, [panoptic, hist]);

  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (!item) return <div className="p-6"><Loading /></div>;

  const total = size ? size.w * size.h : 1;
  const pendingCount = pendingHist ? total - pendingHist[0] : 0;
  const curClass = current == null ? undefined : byId.get(current);
  const polyColor = tool === "fill" ? curClass?.color ?? "#ffffff" : tool === "erase" ? "#ff5b5b" : tool === "accept" ? "#5bd1ff" : "#ffb020";

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={`/data/${dataset.id}`} onClick={() => void flush()} className="shrink-0 text-sm no-underline">← {dataset.name}</Link>
        <span className="min-w-0 truncate text-sm" title={item.path}>{item.name}</span>
        <Tag tone={STATUS_TONE[item.status]}>{t(`data.s_${item.status}`)}</Tag>
        <ItemPeople item={item} />
        <span className={clsx("text-xs", save === "error" ? "text-red" : "text-muted")} role="status" data-testid="mask-save">{t(`annotate.${save}`)}</span>
        <div className="flex-1" />
        <Choice label={t("mask.shape")} value={shape} options={SHAPES} onChange={r.setShape} text={(x) => t(`mask.shape_${x}`)} title={(x) => `${t(`mask.shape_${x}_hint`)} (${SHAPE_KEYS[x].toUpperCase()})`} />
        <Choice label={t("annotate.tool")} value={tool} options={TOOLS} onChange={setTool} text={(x) => t(`mask.tool_${x}`)} title={(x) => `${t(`mask.tool_${x}_hint`)} (${TOOL_KEYS[x].toUpperCase()})`} />
        <button type="button" onClick={undo} disabled={!past.length} title="Ctrl+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!future.length} title="Ctrl+Shift+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.redo")}</button>
        <Button onClick={() => void flush()} disabled={save === "saving"}>{t("common.save")}</Button>
        <button type="button" onClick={() => void go(data.data?.next, "done")} title="Enter" className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("annotate.mark_done")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        {strip && <Strip datasetId={item.dataset_id} walk={walk} current={item.id} onPick={(target) => void go(target)} />}
        {item.kind === "video" || loadError || !size || !layers ? (
          <div className="min-w-0 flex-1 p-6">{item.kind === "video" ? <p className="text-sm text-muted">{t("mask.video")}</p> : loadError ? <ErrorBox error={loadError} /> : <Loading />}</div>
        ) : (
        <MaskStage r={r} size={size} src={ann.imageUrl(item.id)} alt={item.name} zoom={zoom} color={polyColor} onPick={panoptic ? pickAt : undefined}
          canStart={() => { if (tool === "fill" && current == null) { setMessage(t("mask.pick_class")); return false; } return true; }}
          footer={<>
          {r.busy && <p role="status" className="sticky bottom-3 left-3 z-10 mx-3 my-0 w-fit rounded-lg border border-line2 bg-panel/95 px-3 py-2 text-sm">{t("mask.smart_busy")}</p>}
          {region && !r.busy && (
            <div role="dialog" aria-label={t("mask.preview")} className="sticky bottom-3 left-3 z-10 mx-3 flex w-fit items-center gap-3 rounded-lg border border-line2 bg-panel/95 px-3 py-2 text-sm shadow-lg" data-testid="mask-preview">
              <span>{t(`mask.preview_${tool}`, { count: changeCount, name: curClass?.name ?? "" })}</span>
              {tool === "fill" && <span className="text-xs text-muted">{t(`mask.rule_${rule}`)}</span>}
              <Button variant="primary" onClick={apply} disabled={!changeCount}>{t("mask.apply")}</Button>
              {shape === "smart" && tool === "fill" && <Button onClick={propose}>{t("mask.propose")}</Button>}
              <Button variant="ghost" onClick={resetShape}>{t("common.cancel")}</Button>
            </div>
          )}
          </>}>
          <Layer rgba={labelRgba} size={size} testId="mask-label" style={{ opacity }} />
          <Layer rgba={pendingRgba} size={size} testId="mask-pending" className={showPending ? undefined : "hidden"} style={{ opacity: opacity * 0.6, filter: "saturate(0.6)" }} />
          <Layer rgba={previewRgba} size={size} style={{ opacity: 0.7 }} />
        </MaskStage>
        )}
        <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel text-sm">
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.classes")}</h3>
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0" role="radiogroup" aria-label={t("mask.classes")}>
              {classes.map((c, i) => (
                <li key={c.id}>
                  <button type="button" role="radio" aria-checked={current === c.id} onClick={() => pickClass(c.id)}
                    className={clsx("flex h-8 w-full items-center gap-2 rounded-md px-2 text-left", current === c.id ? "bg-hover" : "hover:bg-hover/60")}>
                    <span className="num w-4 text-xs text-muted">{i < 9 ? i + 1 : ""}</span>
                    <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: c.color }} />
                    <span className="truncate">{c.name}</span>
                    {panoptic && <span className="shrink-0 text-[11px] text-muted">{t(isStuff(c) ? "mask.stuff" : "mask.thing")}</span>}
                    <span className="num ml-auto text-xs text-muted" title={t("mask.pixels")}>{perClass ? pct(perClass.get(c.id) ?? 0, total) : ""}</span>
                  </button>
                </li>
              ))}
              <li className="flex h-8 items-center gap-2 px-2 text-muted" data-testid="mask-unlabelled">
                <span className="w-4" /><span className="h-3 w-3 shrink-0 rounded-sm border border-line2" />
                <span>{t("mask.unlabelled")}</span><span className="num ml-auto text-xs">{hist ? pct(hist[0], total) : ""}</span>
              </li>
            </ul>
            <p className="mt-2 mb-0 text-xs text-muted">{t("mask.unlabelled_hint")}</p>
            {unknown.length > 0 && <p role="alert" className="mt-2 mb-0 rounded-md bg-gold-soft px-2 py-1.5 text-xs text-gold">{t("mask.unknown_values", { values: unknown.join(", ") })}</p>}
          </section>
          {panoptic && (
            <section className="border-b border-line p-3" data-testid="segments">
              <h3 className="mt-0 mb-2 flex items-center text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.segments")}<span className="num ml-auto">{objects.length}</span></h3>
              {curClass && !isStuff(curClass) && (
                <button type="button" aria-pressed={object == null} onClick={() => { setObject(null); setTool("fill"); }}
                  className={clsx("mb-1 h-8 w-full rounded-md border px-2 text-left text-[13px]", object == null ? "border-accent bg-accent-soft text-accent" : "border-line2 hover:bg-hover")}>+ {t("mask.new_object", { name: curClass.name })} (N)</button>
              )}
              <ul className="m-0 flex max-h-56 list-none flex-col gap-0.5 overflow-y-auto p-0">
                {objects.map((k) => (
                  <li key={k} className={clsx("flex flex-wrap items-center gap-1 rounded-md", object === k && "bg-hover")}>
                    <button type="button" aria-pressed={object === k} data-testid={`segment-${k}`} onClick={() => pickObject(k)} className="flex h-8 min-w-0 flex-1 items-center gap-2 rounded-md px-2 text-left text-[13px] hover:bg-hover">
                      <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: colors.get(k) ?? "#888" }} />
                      <span className="truncate">{byId.get(layers!.table[k])?.name ?? "?"} <span className="num text-xs text-muted">#{k}</span></span>
                      <span className="num ml-auto text-xs text-muted">{hist ? pct(hist[k], total) : ""}</span>
                    </button>
                    <button type="button" onClick={() => removeObject(k)} aria-label={t("mask.remove_object", { id: k })} title={t("mask.remove_object", { id: k })} className="h-7 w-6 shrink-0 rounded text-xs text-red hover:bg-hover">✕</button>
                    {object === k && (
                      <select value={layers!.table[k]} onChange={(e) => relabelObject(k, Number(e.target.value))} aria-label={t("mask.object_class")} className="mx-2 mb-1 h-7 w-full rounded-md border border-line2 bg-inner px-1 text-xs text-text">
                        {classes.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                      </select>
                    )}
                  </li>
                ))}
              </ul>
              <p className="mt-2 mb-0 text-xs text-muted">{t("mask.segments_hint")}</p>
            </section>
          )}
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.view")}</h3>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.opacity")}
              <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} aria-label={t("mask.opacity")} className="flex-1" />
              <span className="num w-9 text-right text-xs text-muted">{Math.round(opacity * 100)}%</span>
            </label>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.zoom")}
              <input type="range" min={1} max={8} step={0.25} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} aria-label={t("mask.zoom")} className="flex-1" />
              <span className="num w-9 text-right text-xs text-muted">{zoom}×</span>
            </label>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.brush_size")}
              <input type="range" min={1} max={MAX_BRUSH} value={r.brush} onChange={(e) => r.setBrush(Number(e.target.value))} aria-label={t("mask.brush_size")} className="flex-1" />
              <span className="num w-9 text-right text-xs text-muted">{r.brush}</span>
            </label>
            <label className="flex items-center gap-2 text-[13px]"><input type="checkbox" checked={strip} onChange={(e) => setStrip(e.target.checked)} />{t("annotate.toggle_strip")}</label>
          </section>
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.overlap")}</h3>
            <div role="radiogroup" aria-label={t("mask.overlap")} className="flex flex-col gap-1">
              {(["overwrite", "keep"] as const).map((r) => (
                <label key={r} className="flex cursor-pointer items-start gap-2 text-[13px]">
                  <input type="radio" name="mask-rule" checked={rule === r} onChange={() => setRule(r)} className="mt-0.5" />
                  <span>{t(`mask.rule_${r}`)}</span>
                </label>
              ))}
            </div>
            <p className="mt-2 mb-0 text-xs text-muted">{t("mask.rule_hint")}</p>
          </section>
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 flex text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.pending")}<span className="num ml-auto" data-testid="mask-pending-count">{pendingCount ? pct(pendingCount, total) : "0"}</span></h3>
            <label className="mb-2 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={showPending} onChange={(e) => setShowPending(e.target.checked)} />{t("mask.show_pending")} (H)</label>
            <div className="flex flex-wrap gap-2">
              <Button onClick={acceptAll} disabled={!pendingCount}>{t("mask.accept_all")}</Button>
              <Button variant="ghost" onClick={rejectAll} disabled={!pendingCount}>{t("mask.reject_all")}</Button>
            </div>
            <p className="mt-2 mb-0 text-xs text-muted">{t("mask.pending_hint")}</p>
          </section>
          <section className="p-3">
            <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.quick")}</h3>
            <div className="flex flex-wrap gap-2">
              <Button onClick={fillRest} disabled={current == null || !hist?.[0]}>{t("mask.fill_rest", { name: curClass?.name ?? "" })}</Button>
              <Button variant="ghost" onClick={clearAll} disabled={!hist || hist[0] === total}>{t("mask.clear_all")}</Button>
            </div>
            <p className="mt-3 mb-0 text-xs leading-relaxed text-muted">{t(`mask.keys_${shape}`)} {t("mask.keys")}</p>
            {message && <p role="status" className="mt-2 mb-0 text-xs text-gold">{message}</p>}
          </section>
        </aside>
      </div>
    </div>
  );
}

export function pct(n: number, total: number): string {
  if (!n) return "0";
  const v = (100 * n) / total;
  return v < 0.1 ? "<0.1%" : `${v.toFixed(v < 10 ? 1 : 0)}%`;
}
