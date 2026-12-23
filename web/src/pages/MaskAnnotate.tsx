import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Strip } from "../components/ItemStrip";
import { Button, ErrorBox, Loading, Tag } from "../components/ui";
import { ann, STATUS_TONE, type DatasetInfo, type Item, type ItemStatus } from "../lib/annotate";
import {
  acceptPending, fillChanges, fillRegion, histogram, maskRgba, polygonPixels, proposeRegion, rejectPending, strokePixels, UNLABELLED, unknownValues, visiblePending,
  type OverlapRule,
} from "../lib/semseg";

/** How a region is chosen: click a polygon, paint with a brush, or click an object (Segment Anything). */
export type MaskShape = "polygon" | "brush" | "smart";
const SHAPES: MaskShape[] = ["polygon", "brush", "smart"];
const SHAPE_KEYS: Record<MaskShape, string> = { polygon: "p", brush: "b", smart: "g" };
const MAX_BRUSH = 200;

/** What happens to the region: fill with the chosen class, erase back to unlabelled, accept or reject model pixels inside. */
export type MaskTool = "fill" | "erase" | "accept" | "reject";
const TOOLS: MaskTool[] = ["fill", "erase", "accept", "reject"];
const TOOL_KEYS: Record<MaskTool, string> = { fill: "f", erase: "e", accept: "a", reject: "x" };
const HISTORY = 30;

interface Layers { label: Uint8Array; pending: Uint8Array }
type SaveState = "saved" | "dirty" | "saving" | "error";

const RULE_KEY = "cvlib.mask.rule", BRUSH_KEY = "cvlib.mask.brush", OPACITY_KEY = "cvlib.mask.opacity";

/** Whether a key press goes to a field that takes text (radios, checkboxes and sliders leave the keys to the editor). */
export function typesText(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el || !el.tagName) return false;
  if (el.isContentEditable || el.tagName === "TEXTAREA" || el.tagName === "SELECT") return true;
  if (el.tagName !== "INPUT") return false;
  return !["checkbox", "radio", "range", "button", "color", "file"].includes((el as HTMLInputElement).type);
}

/** The pixel annotator of semantic segmentation projects: a class mask per image, edited with polygons. */
export function MaskAnnotate({ id, status, dataset }: { id: number; status?: string; dataset: DatasetInfo }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const classes = dataset.project.labels;
  const colors = useMemo(() => new Map(classes.map((c) => [c.id, c.color])), [classes]);

  const data = useQuery({ queryKey: ["ann", "item", id, status], queryFn: () => ann.item(id, status), staleTime: 0, gcTime: 0 });
  const [item, setItem] = useState<Item | null>(null);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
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
  const [shape, setShapeState] = useState<MaskShape>("polygon");
  const [brush, setBrushState] = useState(() => Math.min(MAX_BRUSH, Math.max(1, Number(localStorage.getItem(BRUSH_KEY)) || 24)));
  const [path, setPath] = useState<number[] | null>(null); // the brush stroke being drawn
  const [clicks, setClicks] = useState<[number, number, number][]>([]); // smart selection: x, y, part of the object?
  const [dragBox, setDragBox] = useState<number[] | null>(null); // smart selection: a box being drawn or used
  const [smart, setSmart] = useState<Uint8Array | null>(null);
  const [busy, setBusy] = useState(false);
  const [points, setPoints] = useState<number[]>([]);
  const [closed, setClosed] = useState(false);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [zoom, setZoom] = useState(1);
  const [message, setMessage] = useState("");
  const [strip, setStrip] = useState(true);
  const setRule = (r: OverlapRule) => { setRuleState(r); localStorage.setItem(RULE_KEY, r); };
  const setOpacity = (v: number) => { setOpacityState(v); localStorage.setItem(OPACITY_KEY, String(v)); };

  const setBrush = (v: number) => { const n = Math.min(MAX_BRUSH, Math.max(1, Math.round(v))); setBrushState(n); localStorage.setItem(BRUSH_KEY, String(n)); };
  const asked = useRef(0); // smart selection: only the answer to the last question counts
  const dragging = useRef<{ x: number; y: number } | null>(null);
  const resetShape = useCallback(() => {
    asked.current++;
    dragging.current = null;
    setPoints([]); setClosed(false); setPath(null); setClicks([]); setDragBox(null); setSmart(null); setBusy(false);
  }, []);
  const setShape = (x: MaskShape) => { resetShape(); setShapeState(x); };

  const latest = useRef({ layers, dirty, item });
  latest.current = { layers, dirty, item };

  /** Save what changed; ``statusChange`` also sets the image status (done, reviewed...). Saves run one at a time,
   * in order (the server never gets an older mask after a newer one), and each saves the layers as they were when
   * it was asked for; an edit made while it runs stays unsaved and is saved next. */
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const flush = useCallback((statusChange?: ItemStatus): Promise<boolean> => {
    const snap = latest.current;
    const run = async (): Promise<boolean> => {
      const { layers: l, dirty: d, item: it } = snap;
      if (!l || !it || (!d.label && !d.pending && !statusChange)) return true;
      if (latest.current.item?.id === it.id) setSave("saving");
      try {
        if (d.pending) await ann.saveMask(it.id, l.pending, "pending");
        const next = d.label || statusChange
          ? await ann.saveMask(it.id, l.label, "label", statusChange ?? (it.status === "unlabeled" ? "in_progress" : undefined))
          : it;
        if (latest.current.item?.id === it.id) {
          setItem(next);
          if (latest.current.layers === l) { setDirty({ label: false, pending: false }); setSave("saved"); } else setSave("dirty");
        }
        void qc.invalidateQueries({ queryKey: ["ann", "items"] });
        void qc.invalidateQueries({ queryKey: ["ann", "dataset"] });
        return true;
      } catch (e) {
        if (latest.current.item?.id === it.id) setSave("error");
        setMessage(e instanceof Error ? e.message : String(e));
        return false;
      }
    };
    const p = queue.current.then(run, run);
    queue.current = p.catch(() => undefined);
    return p;
  }, [qc]);

  // load both layers of the image (a fresh image: zeros, nothing labelled)
  useEffect(() => {
    if (!data.data) return;
    let live = true;
    const it = data.data.item;
    // another image opened without go() (browser back / forward): save the edits of the one it replaces
    if (latest.current.item && latest.current.item.id !== it.id) void flush();
    latest.current = { layers: null, dirty: { label: false, pending: false }, item: it }; // before that save runs
    setItem(it);
    setLayers(null); setPast([]); setFuture([]); resetShape(); setDirty({ label: false, pending: false }); setSave("saved");
    setLoadError(null);
    if (it.kind === "video") return;
    Promise.all([ann.mask(it.id, "label"), ann.mask(it.id, "pending")]).then(([l, p]) => {
      if (!live) return;
      if (!l.width || !l.height) throw new Error(t("mask.no_size", { name: it.name })); // the file cannot be read
      setSize({ w: l.width, h: l.height });
      setLayers({ label: l.data, pending: p.data });
    }).catch((e) => live && setLoadError(e));
    return () => { live = false; };
  }, [data.data]); // eslint-disable-line react-hooks/exhaustive-deps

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
    if (target != null) navigate(`/annotate/${target}${status ? `?status=${status}` : ""}`);
    else if (statusChange) setMessage(t("annotate.end"));
  }, [flush, navigate, status, t]);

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

  // the closed polygon's pixels and what applying the tool would change (the preview)
  const region = useMemo(() => {
    if (shape === "smart") return smart;
    return closed && size ? polygonPixels(points, size.w, size.h) : null;
  }, [shape, smart, closed, points, size]);
  const changes = useMemo(() => {
    if (!region || !layers) return null;
    if (tool === "fill") return current == null ? null : fillChanges(layers.label, region, current, rule);
    if (tool === "erase") return fillChanges(layers.label, region, UNLABELLED, "overwrite");
    const vis = visiblePending(layers.label, layers.pending);
    return region.map((v, i) => (v && vis[i] ? 1 : 0));
  }, [region, layers, tool, current, rule]);
  const changeCount = useMemo(() => (changes ? histogram(changes)[1] : 0), [changes]);

  const applyRegion = useCallback((region: Uint8Array) => {
    if (!layers) return;
    if (tool === "fill" && current != null) edit({ ...layers, label: fillRegion(layers.label, region, current, rule) }, { label: true });
    else if (tool === "erase") edit({ ...layers, label: fillRegion(layers.label, region, UNLABELLED, "overwrite") }, { label: true });
    else if (tool === "accept") edit(acceptPending(layers.label, layers.pending, region, classes.map((c) => c.id)), { label: true, pending: true });
    else if (tool === "reject") edit({ ...layers, pending: rejectPending(layers.pending, region) }, { pending: true });
    resetShape();
  }, [layers, tool, current, rule, edit, classes, resetShape]);
  const apply = () => { if (region) applyRegion(region); };
  const cancel = resetShape;
  /** Keep a smart selection as a prediction: a person accepts or rejects it later, like a model's. */
  const propose = () => {
    if (!region || !layers || current == null) return;
    edit({ ...layers, pending: proposeRegion(layers.label, layers.pending, region, current) }, { pending: true });
    resetShape();
  };
  const ask = (nextClicks: [number, number, number][], box: number[] | null) => {
    setClicks(nextClicks); setDragBox(box);
    const n = ++asked.current;
    if (!item || (!nextClicks.length && !box)) { setSmart(null); setBusy(false); return; }
    setBusy(true); setMessage("");
    ann.assist(item.id, nextClicks, box).then(
      (m) => { if (asked.current === n) { setSmart(m); setBusy(false); } },
      (e) => { if (asked.current === n) { setSmart(null); setBusy(false); setMessage(e instanceof Error ? e.message : String(e)); } });
  };

  const acceptAll = () => layers && edit(acceptPending(layers.label, layers.pending, null, classes.map((c) => c.id)), { label: true, pending: true });
  const rejectAll = () => layers && edit({ ...layers, pending: rejectPending(layers.pending) }, { pending: true });
  const fillRest = () => {
    if (!layers || current == null) return;
    edit({ ...layers, label: fillRegion(layers.label, new Uint8Array(layers.label.length).fill(1), current, "keep") }, { label: true });
  };
  const clearAll = () => layers && edit({ ...layers, label: new Uint8Array(layers.label.length) }, { label: true });

  // ------------------------------------------------------------------ layout and drawing
  const wrap = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: 800, h: 600 });
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, [item?.id]);
  const fit = size ? Math.min((box.w - 24) / size.w, (box.h - 24) / size.h) : 1;
  const s = Math.max(fit, 0.01) * zoom;

  const labelCanvas = useRef<HTMLCanvasElement>(null);
  const pendingCanvas = useRef<HTMLCanvasElement>(null);
  const previewCanvas = useRef<HTMLCanvasElement>(null);
  const paint = (c: HTMLCanvasElement | null, px: Uint8ClampedArray | null) => {
    if (!c || !size) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, size.w, size.h);
    if (px) ctx.putImageData(new ImageData(px as Uint8ClampedArray<ArrayBuffer>, size.w, size.h), 0, 0);
  };
  useEffect(() => { if (layers) paint(labelCanvas.current, maskRgba(layers.label, colors)); }, [layers, colors]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { paint(previewCanvas.current, changes ? maskRgba(changes, new Map(), changes) : null); }, [changes]); // eslint-disable-line react-hooks/exhaustive-deps

  const toImage = (e: RPointerEvent<SVGSVGElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left) / s, 0), size!.w), Math.min(Math.max((e.clientY - r.top) / s, 0), size!.h)];
  };
  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    if (!size || !layers || (e.button !== 0 && !(shape === "smart" && e.button === 2))) return;
    if (tool === "fill" && current == null) { setMessage(t("mask.pick_class")); return; }
    const [x, y] = toImage(e);
    if (shape === "brush") { e.currentTarget.setPointerCapture?.(e.pointerId); setPath([x, y]); return; }
    if (shape === "smart") {
      if (e.button === 2 || e.altKey) { if (clicks.length || dragBox) ask([...clicks, [x, y, 0]], dragBox); return; }
      e.currentTarget.setPointerCapture?.(e.pointerId);
      dragging.current = { x, y };
      return;
    }
    if (closed) return;
    const n = points.length / 2;
    if (n >= 3 && Math.hypot((points[0] - x) * s, (points[1] - y) * s) < 9) { setClosed(true); return; }
    setPoints((p) => [...p, Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
  };

  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    if (!size) return;
    const [x, y] = toImage(e);
    setHover([x, y]);
    if (path) setPath((p) => (p && Math.hypot(p[p.length - 2] - x, p[p.length - 1] - y) >= 0.5 ? [...p, x, y] : p));
    const from = dragging.current;
    if (from && Math.hypot(from.x - x, from.y - y) * s > 6) setDragBox([Math.min(from.x, x), Math.min(from.y, y), Math.max(from.x, x), Math.max(from.y, y)]);
  };
  const onUp = (e: RPointerEvent<SVGSVGElement>) => {
    if (!size) return;
    const [x, y] = toImage(e);
    if (path) { applyRegion(strokePixels([...path, x, y], brush, size.w, size.h)); return; }
    const from = dragging.current;
    dragging.current = null;
    if (!from) return;
    if (Math.hypot(from.x - x, from.y - y) * s > 6 && x !== from.x && y !== from.y) ask([], [Math.min(from.x, x), Math.min(from.y, y), Math.max(from.x, x), Math.max(from.y, y)]);
    else ask([...clicks, [from.x, from.y, 1]], dragBox);
  };

  // ------------------------------------------------------------------ keys
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e: KeyboardEvent) => {
    if (typesText(e.target)) return;
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); redo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "s") { e.preventDefault(); void flush(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Enter") {
      e.preventDefault();
      if (region) apply();
      else if (busy || path) return;
      else if (points.length >= 6) setClosed(true);
      else void go(data.data?.next, e.shiftKey ? "reviewed" : "done");
      return;
    }
    if (e.key === "Escape") { cancel(); return; }
    if (e.key === "Backspace" && shape === "smart" && (clicks.length || dragBox)) { e.preventDefault(); if (clicks.length) ask(clicks.slice(0, -1), dragBox); else ask([], null); return; }
    if (e.key === "Backspace" && points.length && !closed) { e.preventDefault(); setPoints((p) => p.slice(0, -2)); return; }
    if (/^[1-9]$/.test(e.key) && classes[Number(e.key) - 1]) { setCurrent(classes[Number(e.key) - 1].id); setTool("fill"); return; }
    const toolByKey = TOOLS.find((x) => TOOL_KEYS[x] === k);
    if (toolByKey && !e.shiftKey) { setTool(toolByKey); return; }
    const shapeByKey = SHAPES.find((x) => SHAPE_KEYS[x] === k);
    if (shapeByKey && !e.shiftKey) { setShape(shapeByKey); return; }
    if (e.key === "[" || e.key === "]") { setBrush(e.key === "]" ? Math.max(brush + 1, brush * 1.25) : Math.min(brush - 1, brush / 1.25)); return; }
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
  const unknown = useMemo(() => (layers ? unknownValues(layers.label, classes.map((c) => c.id)) : []), [layers, classes]);
  useEffect(() => { if (visible) paint(pendingCanvas.current, maskRgba(visible, colors)); }, [visible, colors]); // eslint-disable-line react-hooks/exhaustive-deps

  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (!item) return <div className="p-6"><Loading /></div>;

  const total = size ? size.w * size.h : 1;
  const pendingCount = pendingHist ? total - pendingHist[0] : 0;
  const curClass = classes.find((c) => c.id === current);
  const stroke = 2 / s;
  const polyColor = tool === "fill" ? curClass?.color ?? "#ffffff" : tool === "erase" ? "#ff5b5b" : tool === "accept" ? "#5bd1ff" : "#ffb020";

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={`/data/${dataset.id}`} onClick={() => void flush()} className="shrink-0 text-sm no-underline">← {dataset.name}</Link>
        <span className="min-w-0 truncate text-sm" title={item.path}>{item.name}</span>
        <Tag tone={STATUS_TONE[item.status]}>{t(`data.s_${item.status}`)}</Tag>
        <span className={clsx("text-xs", save === "error" ? "text-red" : "text-muted")} role="status" data-testid="mask-save">{t(`annotate.${save}`)}</span>
        <div className="flex-1" />
        <div role="radiogroup" aria-label={t("mask.shape")} className="flex overflow-hidden rounded-lg border border-line2">
          {SHAPES.map((x) => (
            <button key={x} type="button" role="radio" aria-checked={shape === x} title={`${t(`mask.shape_${x}_hint`)} (${SHAPE_KEYS[x].toUpperCase()})`} onClick={() => setShape(x)}
              className={clsx("h-9 px-3 text-[13px]", shape === x ? "bg-hover text-text" : "text-muted hover:text-text")}>{t(`mask.shape_${x}`)}</button>
          ))}
        </div>
        <div role="radiogroup" aria-label={t("annotate.tool")} className="flex overflow-hidden rounded-lg border border-line2">
          {TOOLS.map((x) => (
            <button key={x} type="button" role="radio" aria-checked={tool === x} title={`${t(`mask.tool_${x}_hint`)} (${TOOL_KEYS[x].toUpperCase()})`} onClick={() => { setTool(x); }}
              className={clsx("h-9 px-3 text-[13px]", tool === x ? "bg-hover text-text" : "text-muted hover:text-text")}>{t(`mask.tool_${x}`)}</button>
          ))}
        </div>
        <button type="button" onClick={undo} disabled={!past.length} title="Ctrl+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!future.length} title="Ctrl+Shift+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.redo")}</button>
        <Button onClick={() => void flush()} disabled={save === "saving"}>{t("common.save")}</Button>
        <button type="button" onClick={() => void go(data.data?.next, "done")} title="Enter" className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("annotate.mark_done")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        {strip && <Strip datasetId={item.dataset_id} status={status} current={item.id} onPick={(target) => void go(target)} />}
        <div ref={wrap} className="relative min-w-0 flex-1 overflow-auto bg-[#0b0d10]" data-testid="mask-stage">
          {item.kind === "video" ? <p className="p-6 text-sm text-muted">{t("mask.video")}</p> : loadError ? <div className="p-6"><ErrorBox error={loadError} /></div> : !size || !layers ? <Loading /> : (
            <div className="relative m-3" style={{ width: size.w * s, height: size.h * s }}>
              <img src={ann.imageUrl(item.id)} alt={item.name} draggable={false} className="absolute inset-0 h-full w-full select-none" style={{ imageRendering: s > 2 ? "pixelated" : "auto" }} />
              <canvas ref={labelCanvas} width={size.w} height={size.h} data-testid="mask-label" className="pointer-events-none absolute inset-0 h-full w-full" style={{ opacity, imageRendering: "pixelated" }} />
              <canvas ref={pendingCanvas} width={size.w} height={size.h} data-testid="mask-pending" className={clsx("pointer-events-none absolute inset-0 h-full w-full", !showPending && "hidden")} style={{ opacity: opacity * 0.6, imageRendering: "pixelated", filter: "saturate(0.6)" }} />
              <canvas ref={previewCanvas} width={size.w} height={size.h} className="pointer-events-none absolute inset-0 h-full w-full" style={{ opacity: 0.7, imageRendering: "pixelated" }} />
              <svg viewBox={`0 0 ${size.w} ${size.h}`} className="absolute inset-0 h-full w-full cursor-crosshair" data-testid="mask-canvas"
                onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={cancel} onPointerLeave={() => setHover(null)}
                onContextMenu={(e) => { if (shape === "smart") e.preventDefault(); }}
                onDoubleClick={() => { if (points.length >= 6) setClosed(true); }}>
                {path && <polyline points={(path.length === 2 ? [...path, path[0] + 0.01, path[1]] : path).join(" ")} fill="none" stroke={polyColor} strokeOpacity={0.6} strokeWidth={brush} strokeLinecap="round" strokeLinejoin="round" data-testid="mask-stroke" />}
                {shape === "brush" && hover && <circle cx={hover[0]} cy={hover[1]} r={brush / 2} fill="none" stroke={polyColor} strokeWidth={stroke} />}
                {shape === "smart" && dragBox && <rect x={dragBox[0]} y={dragBox[1]} width={dragBox[2] - dragBox[0]} height={dragBox[3] - dragBox[1]} fill="none" stroke={polyColor} strokeWidth={stroke} strokeDasharray={`${6 / s}`} />}
                {shape === "smart" && clicks.map(([x, y, inside], i) => <circle key={i} cx={x} cy={y} r={5 / s} fill={inside ? "#2ecc71" : "#ff5b5b"} stroke="#fff" strokeWidth={1.5 / s} data-testid="mask-click" />)}
                {points.length > 0 && (
                  <>
                    <polygon points={points.join(" ")} fill={closed ? "none" : `${polyColor}33`} stroke={polyColor} strokeWidth={stroke} />
                    {!closed && hover && <polyline points={`${points[points.length - 2]},${points[points.length - 1]} ${hover[0]},${hover[1]}`} stroke={polyColor} strokeWidth={stroke} strokeDasharray={`${4 / s}`} fill="none" />}
                    {Array.from({ length: points.length / 2 }, (_, i) => <circle key={i} cx={points[2 * i]} cy={points[2 * i + 1]} r={(i === 0 ? 5 : 3) / s} fill={i === 0 ? polyColor : "#fff"} stroke="#000" strokeWidth={1 / s} />)}
                  </>
                )}
              </svg>
            </div>
          )}
          {busy && <p role="status" className="sticky bottom-3 left-3 z-10 mx-3 my-0 w-fit rounded-lg border border-line2 bg-panel/95 px-3 py-2 text-sm">{t("mask.smart_busy")}</p>}
          {region && !busy && (
            <div role="dialog" aria-label={t("mask.preview")} className="sticky bottom-3 left-3 z-10 mx-3 flex w-fit items-center gap-3 rounded-lg border border-line2 bg-panel/95 px-3 py-2 text-sm shadow-lg" data-testid="mask-preview">
              <span>{t(`mask.preview_${tool}`, { count: changeCount, name: curClass?.name ?? "" })}</span>
              {tool === "fill" && <span className="text-xs text-muted">{t(`mask.rule_${rule}`)}</span>}
              <Button variant="primary" onClick={apply} disabled={!changeCount}>{t("mask.apply")}</Button>
              {shape === "smart" && tool === "fill" && <Button onClick={propose}>{t("mask.propose")}</Button>}
              <Button variant="ghost" onClick={cancel}>{t("common.cancel")}</Button>
            </div>
          )}
        </div>
        <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel text-sm">
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.classes")}</h3>
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0" role="radiogroup" aria-label={t("mask.classes")}>
              {classes.map((c, i) => (
                <li key={c.id}>
                  <button type="button" role="radio" aria-checked={current === c.id} onClick={() => { setCurrent(c.id); setTool("fill"); }}
                    className={clsx("flex h-8 w-full items-center gap-2 rounded-md px-2 text-left", current === c.id ? "bg-hover" : "hover:bg-hover/60")}>
                    <span className="num w-4 text-xs text-muted">{i < 9 ? i + 1 : ""}</span>
                    <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: c.color }} />
                    <span className="truncate">{c.name}</span>
                    <span className="num ml-auto text-xs text-muted" title={t("mask.pixels")}>{hist ? pct(hist[c.id], total) : ""}</span>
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
              <input type="range" min={1} max={MAX_BRUSH} value={brush} onChange={(e) => setBrush(Number(e.target.value))} aria-label={t("mask.brush_size")} className="flex-1" />
              <span className="num w-9 text-right text-xs text-muted">{brush}</span>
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

function pct(n: number, total: number): string {
  if (!n) return "0";
  const v = (100 * n) / total;
  return v < 0.1 ? "<0.1%" : `${v.toFixed(v < 10 ? 1 : 0)}%`;
}
