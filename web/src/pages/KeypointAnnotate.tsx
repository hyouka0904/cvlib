import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Strip } from "../components/ItemStrip";
import { FrameBar, neighbourFrame, TracksPanel, type TrackScope } from "../components/KeypointVideo";
import { gone, InstanceList, Instances, type Inst } from "../components/KeypointShapes";
import { ItemPeople } from "../components/PeoplePanel";
import { Button, ErrorBox, Loading, Tag } from "../components/ui";
import { ann, STATUS_TONE, type Ann, type DatasetInfo } from "../lib/annotate";
import { inConflict } from "../lib/conflict";
import { useEditing } from "../lib/editing";
import {
  acceptPoint, asPending, attrsOf, blankAttrs, clearPoint, kpColor, nextFree, pendingPoints, points, rejectPoint, resolveAll, setPoint, toggleVisibility,
  type KpAttrs, type Skeleton,
} from "../lib/keypoints";
import { useStable } from "../lib/stable";
import { typesText } from "../components/MaskStage";

const HISTORY = 50;
const MIN_BOX = 2;
type Mode = "point" | "box";
type Drag =
  | { kind: "draw"; x: number; y: number; cx: number; cy: number }
  | { kind: "point"; inst: number; i: number; moved: boolean }
  | { kind: "corner"; inst: number; corner: number; geom: number[]; moved: boolean }
  | { kind: "move"; inst: number; x: number; y: number; geom: number[]; moved: boolean };

/** Where a moved box may start: inside the image, or (a box larger than the image, e.g. imported) still covering it. */
export function clampMove(start: number, size: number, extent: number): number {
  const lo = Math.min(0, extent - size), hi = Math.max(0, extent - size);
  return Math.min(Math.max(start, lo), hi);
}

const NO_SKELETON: Skeleton = { keypoints: [], edges: [], flip_pairs: [] };
const NO_FRAMES = { frames: [], tracks: [] };
interface Labels { insts: Inst[]; others: Ann[] } // others: annotations this editor does not show (kept as they are)
const NO_LABELS: Labels = { insts: [], others: [] };
const toAnns = ({ insts, others }: Labels): Ann[] => [
  ...others, ...insts.map(({ ann: a, attrs }) => ({ ...a, attributes: { ...a.attributes, ...attrs } })),
];

/** The keypoint annotator: instance boxes with the skeleton's points, placed and dragged in order; per-point
 * visibility (visible / occluded / unlabelled) and per-point review of predicted (pending) points. A video is
 * edited frame by frame (``?frame=`` in the address): each frame is loaded and saved on its own, and an instance
 * belongs to a track by its Track ID. */
export function KeypointAnnotate({ id, walk, dataset }: { id: number; walk?: string; dataset: DatasetInfo }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const label = dataset.project.labels[0];
  const sk = label?.skeleton ?? NO_SKELETON;
  const K = sk.keypoints.length;

  const [params, setParams] = useSearchParams();
  const wanted = Math.max(0, Math.floor(Number(params.get("frame")) || 0));
  const data = useQuery({ queryKey: ["ann", "item", id, walk, wanted], queryFn: () => ann.item(id, walk, wanted), staleTime: 0, gcTime: 0, refetchOnReconnect: false });
  const [sel, setSel] = useState<number | null>(null);
  const [active, setActive] = useState<number>(0);
  const [mode, setMode] = useState<Mode>("box");
  const [zoom, setZoom] = useState(1);
  const [showEdges, setShowEdges] = useState(true);
  const [showNames, setShowNames] = useState(false);
  const [strip, setStrip] = useState(true);
  const [drag, setDrag] = useState<Drag | null>(null);

  const editing = useEditing<Labels>(walk, {
    delay: 1200, limit: HISTORY, refetch: data.refetch,
    send: async ({ item: it, frame: at, value, status }) => {
      const st = status ?? (it.status === "unlabeled" && value.insts.length ? "in_progress" : undefined);
      return (await (at != null ? ann.save(it.id, toAnns(value), st, at) : ann.save(it.id, toAnns(value), st))).item;
    },
    saved: (it) => {
      if (it.kind === "video") void qc.invalidateQueries({ queryKey: ["ann", "kpt-frames", it.id] });
      void qc.invalidateQueries({ queryKey: ["ann", "stats"] });
    },
  });
  const { session, item, save, go, message, setMessage } = editing;
  const { insts } = editing.value ?? NO_LABELS;
  const frame = editing.frame ?? 0; // the frame the shown instances belong to
  const video = item?.kind === "video";
  const index = useQuery({ queryKey: ["ann", "kpt-frames", id], queryFn: () => ann.keypointFrames(id), enabled: video, staleTime: 0 });
  const idx = index.data ?? NO_FRAMES;
  const wantTrack = useRef<number | null>(null); // the track to select again on the next frame

  useEffect(() => {
    if (!data.data) return;
    const it = data.data.item;
    if (session.state.item && session.state.item.id !== it.id) wantTrack.current = null;
    session.open({
      item: it, frame: it.kind === "video" ? wanted : undefined, version: data.data.version,
      value: {
        insts: data.data.annotations.filter((a) => a.shape_type === "keypoints").map((a) => ({ ann: a, attrs: attrsOf(a, K) })),
        others: data.data.annotations.filter((a) => a.shape_type !== "keypoints"),
      },
    });
    const list = session.state.value!.insts;
    const same = list.findIndex((x) => !gone(x) && x.ann.track_id != null && x.ann.track_id === wantTrack.current);
    const first = same >= 0 ? same : list.findIndex((x) => !gone(x));
    setSel(first >= 0 ? first : null);
    if (same < 0) setActive(first >= 0 ? nextFree(list[first].attrs) ?? 0 : 0); // following a track: keep the point
    setMode(list.length ? "point" : "box");
    setMessage("");
  }, [data.data, editing.again]); // eslint-disable-line react-hooks/exhaustive-deps

  /** Commit a new list of instances; ``group``: see :meth:`Editing.edit`. */
  const edit = (next: Inst[], group?: number) => session.state.value && session.edit({ ...session.state.value, insts: next }, group);
  const editAttrs = (inst: number, f: (a: KpAttrs) => KpAttrs, group?: number) => {
    const cur = session.state.value?.insts ?? [];
    const nextA = f(cur[inst].attrs);
    if (nextA === cur[inst].attrs) return;
    edit(cur.map((x, j) => (j === inst ? { ...x, attrs: nextA } : x)), group);
  };
  const undo = () => { session.undo(); setSel((n) => (n != null && n < (session.state.value?.insts.length ?? 0) ? n : null)); };
  const redo = () => session.redo();

  const removeInst = (i: number) => {
    const x = insts[i];
    const marker: Inst = { ann: { ...x.ann, attributes: { _deleted: true } }, attrs: blankAttrs(K) };
    edit(video && x.ann.source === "model" ? insts.map((y, j) => (j === i ? marker : y)) : insts.filter((_, j) => j !== i));
    setSel(null);
  };
  const acceptAll = (accept: boolean) => edit(insts.map((x) => ({ ...x, attrs: resolveAll(x.attrs, accept) })));

  // ------------------------------------------------------------------ frames and tracks of a video
  const frames = item?.frames ?? 0;
  const selTrack = sel != null ? insts[sel]?.ann.track_id : null;
  const seek = async (f: number, track: number | null | undefined = selTrack) => {
    if (!video || !Number.isFinite(f)) return;
    const to = Math.min(Math.max(f, 0), Math.max(frames - 1, 0));
    wantTrack.current = track ?? null;
    if (to === frame) {
      const n = insts.findIndex((x) => !gone(x) && x.ann.track_id === track);
      if (n >= 0) setSel(n);
      return;
    }
    if (!(await session.flush())) return;
    setParams((p) => { const n = new URLSearchParams(p); n.set("frame", String(to)); return n; }, { replace: true });
  };
  const usedHere = new Set(insts.filter((x) => !gone(x)).map((x) => x.ann.track_id));
  const newTrackId = () => {
    const follow = wantTrack.current;
    if (follow != null && !usedHere.has(follow)) return follow; // the track followed here has no box on this frame yet
    return Math.max(0, ...idx.tracks.map((x) => x.track_id), ...insts.map((x) => x.ann.track_id ?? 0)) + 1;
  };
  const before = neighbourFrame(idx.frames, frame, -1);
  const copyPrevious = async () => {
    if (!video || !item || before == null) return;
    const at = frame;
    try {
      const prev = await ann.item(item.id, undefined, before);
      if (!session.holds(item.id, at)) return;
      const cur = session.state.value!.insts;
      const have = new Set(cur.map((x) => x.ann.track_id));
      const add = prev.annotations.filter((a) => a.shape_type === "keypoints" && !a.attributes?._deleted && !have.has(a.track_id)).map((a) => {
        const attrs = asPending(attrsOf(a, K));
        return { ann: { ...a, id: undefined, frame: at, source: "manual", confidence: null, attributes: { ...attrs } }, attrs };
      });
      if (!add.length) { setMessage(t("kpt.copy_none", { frame: before })); return; }
      edit([...cur, ...add]);
      setSel(cur.length); setMode("point");
    } catch (e) { setMessage(e instanceof Error ? e.message : String(e)); }
  };
  const changeTrack = async (to: number, scope: TrackScope) => {
    if (!item || selTrack == null || !(await session.flush())) return;
    try {
      const range = scope === "all" ? {} : scope === "rest" ? { start: frame } : { start: frame, end: frame };
      await ann.changeTrack(item.id, { track_id: selTrack, to, ...range });
      wantTrack.current = to;
      await Promise.all([data.refetch(), index.refetch()]);
    } catch (e) { setMessage(e instanceof Error ? e.message : String(e)); }
  };

  // ------------------------------------------------------------------ geometry
  const wrap = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: 800, h: 600 });
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, [item?.id]);
  const W = item?.width || 1, H = item?.height || 1;
  const fit = Math.min((box.w - 24) / W, (box.h - 24) / H);
  const s = Math.max(fit, 0.01) * zoom;
  const canvasRef = useRef<HTMLDivElement>(null);
  const toImage = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = canvasRef.current!.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left) / s, 0), W), Math.min(Math.max((e.clientY - r.top) / s, 0), H)];
  };

  const placeActive = (x: number, y: number) => {
    if (sel == null || !insts[sel]) return;
    const nextA = setPoint(insts[sel].attrs, active, x, y);
    editAttrs(sel, () => nextA);
    setActive(nextFree(nextA, active) ?? active);
  };

  const dragNo = useRef(0); // the moves of one drag are one step to undo
  const onDown = (e: RPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !item) return;
    const [x, y] = toImage(e);
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    if (mode === "box" || sel == null) { setDrag({ kind: "draw", x, y, cx: x, cy: y }); return; }
    placeActive(x, y);
  };
  const startPoint = (e: RPointerEvent, inst: number, i: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    canvasRef.current?.setPointerCapture(e.pointerId);
    setSel(inst); setActive(i); setMode("point");
    dragNo.current += 1;
    setDrag({ kind: "point", inst, i, moved: false });
  };
  const startCorner = (e: RPointerEvent, inst: number, corner: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    canvasRef.current?.setPointerCapture(e.pointerId);
    dragNo.current += 1;
    setDrag({ kind: "corner", inst, corner, geom: [...insts[inst].ann.geometry], moved: false });
  };
  const startMove = (e: RPointerEvent, inst: number) => {
    if (e.button !== 0 || mode !== "box") return; // in point mode a click inside a box places the point
    e.stopPropagation();
    canvasRef.current?.setPointerCapture(e.pointerId);
    const [x, y] = toImage(e);
    setSel(inst);
    dragNo.current += 1;
    setDrag({ kind: "move", inst, x, y, geom: [...insts[inst].ann.geometry], moved: false });
  };
  const onPoint = useStable(startPoint), onCorner = useStable(startCorner), onBox = useStable(startMove), onRemove = useStable(removeInst);
  const onPick = useStable((n: number) => { setSel(n); setMode("point"); setActive(nextFree(insts[n].attrs) ?? 0); });
  const onMove = (e: RPointerEvent<HTMLDivElement>) => {
    if (!drag) return;
    const [x, y] = toImage(e);
    if (drag.kind === "draw") setDrag({ ...drag, cx: x, cy: y });
    else if (drag.kind === "point") {
      editAttrs(drag.inst, (a) => setPoint(a, drag.i, x, y), dragNo.current);
      if (!drag.moved) setDrag({ ...drag, moved: true });
    } else if (drag.kind === "corner") {
      const [gx, gy, gw, gh] = drag.geom;
      const xs = drag.corner % 2 === 0 ? [x, gx + gw] : [gx, x];
      const ys = drag.corner < 2 ? [y, gy + gh] : [gy, y];
      // never thinner than MIN_BOX: the server refuses a box without width or height, and every save would fail
      const g = [Math.min(...xs), Math.min(...ys), Math.max(Math.abs(xs[1] - xs[0]), MIN_BOX), Math.max(Math.abs(ys[1] - ys[0]), MIN_BOX)]
        .map((v) => Math.round(v * 100) / 100);
      edit(insts.map((it, j) => (j === drag.inst ? { ...it, ann: { ...it.ann, geometry: g, source: "manual" } } : it)), dragNo.current);
      if (!drag.moved) setDrag({ ...drag, moved: true });
    } else if (drag.kind === "move") {
      const [gx, gy, gw, gh] = drag.geom;
      const dx = x - drag.x, dy = y - drag.y;
      const g = [clampMove(gx + dx, gw, W), clampMove(gy + dy, gh, H), gw, gh].map((v) => Math.round(v * 100) / 100);
      edit(insts.map((it, j) => (j === drag.inst ? { ...it, ann: { ...it.ann, geometry: g, source: "manual" } } : it)), dragNo.current);
      if (!drag.moved) setDrag({ ...drag, moved: true });
    }
  };
  const onUp = () => {
    if (!drag) return;
    if (drag.kind === "draw") {
      const x0 = Math.min(drag.x, drag.cx), y0 = Math.min(drag.y, drag.cy);
      const w = Math.abs(drag.cx - drag.x), h = Math.abs(drag.cy - drag.y);
      if (w >= MIN_BOX && h >= MIN_BOX && label) {
        const a: Ann = {
          shape_type: "keypoints", geometry: [x0, y0, w, h].map((v) => Math.round(v * 100) / 100), label_id: label.id,
          attributes: blankAttrs(K) as unknown as Record<string, unknown>, source: "manual", status: "accepted", confidence: null, flag: "",
          ...(video ? { frame, track_id: newTrackId() } : {}),
        };
        edit([...insts, { ann: a, attrs: blankAttrs(K) }]);
        setSel(insts.length); setActive(0); setMode("point");
      }
    }
    setDrag(null);
  };

  // ------------------------------------------------------------------ keys
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e: KeyboardEvent) => {
    if (inConflict()) return;
    if (typesText(e.target)) return;
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); redo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === "s") { e.preventDefault(); void session.flush(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Enter") { e.preventDefault(); void go(data.data?.next, e.shiftKey ? "reviewed" : "done"); return; }
    if (k === "b") { setMode("box"); return; }
    if (k === "p") { setMode("point"); return; }
    if (k === "e") { setShowEdges((v) => !v); return; }
    if (video && (k === "," || e.key === "ArrowLeft")) { e.preventDefault(); void seek(frame - 1); return; }
    if (video && (k === "." || e.key === "ArrowRight")) { e.preventDefault(); void seek(frame + 1); return; }
    if (video && k === "n") { const f = neighbourFrame(idx.frames, frame, 1, true); if (f != null) void seek(f); return; }
    if (video && k === "c") { void copyPrevious(); return; }
    if (k === "d" || e.key === "ArrowRight") { void go(data.data?.next); return; }
    if (k === "s" || e.key === "ArrowLeft") { void go(data.data?.prev); return; }
    const shown = insts.map((x, i) => (gone(x) ? -1 : i)).filter((i) => i >= 0);
    if (e.key === "Tab" && shown.length) {
      e.preventDefault();
      const here = sel == null ? -1 : shown.indexOf(sel);
      const n = shown[here < 0 ? 0 : (here + (e.shiftKey ? shown.length - 1 : 1)) % shown.length];
      setSel(n); setMode("point"); setActive(nextFree(insts[n].attrs) ?? 0);
      return;
    }
    if (sel == null || !insts[sel]) return;
    if (e.key === "ArrowDown" || k === "]") { e.preventDefault(); setActive((a) => (a + 1) % K); return; }
    if (e.key === "ArrowUp" || k === "[") { e.preventDefault(); setActive((a) => (a + K - 1) % K); return; }
    if (k === "v") editAttrs(sel, (a) => toggleVisibility(a, active));
    else if (k === "a" && e.shiftKey) acceptAll(true);
    else if (k === "a") { editAttrs(sel, (a) => acceptPoint(a, active)); setActive((a) => (a + 1) % K); }
    else if (k === "x") editAttrs(sel, (a) => rejectPoint(a, active));
    else if (e.key === "Backspace" || e.key === "Delete") {
      e.preventDefault();
      if (e.shiftKey) removeInst(sel); else editAttrs(sel, (a) => clearPoint(a, active));
    } else if (e.key === "Escape") { setSel(null); setMode("box"); }
  };
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyRef.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);

  const g = t("annotate.title");
  const commands: PaletteItem[] = [
    { id: "kp:done", group: g, label: t("annotate.mark_done"), hint: "Enter", run: () => void go(data.data?.next, "done") },
    { id: "kp:accept", group: g, label: t("kpt.accept_all"), hint: "Shift+A", run: () => acceptAll(true) },
    { id: "kp:reject", group: g, label: t("kpt.reject_all"), run: () => acceptAll(false) },
    { id: "kp:back", group: g, label: t("annotate.back"), run: () => void session.flush().then(() => navigate(`/data/${dataset.id}`)) },
  ];
  usePageCommands("annotate", commands);

  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (!item) return <div className="p-6"><Loading /></div>;
  if (!K) return <div className="p-6"><ErrorBox error={new Error(t("kpt.no_skeleton"))} /></div>;

  const pendingTotal = insts.reduce((n, x) => n + pendingPoints(x.attrs), 0);
  const cur = sel != null ? insts[sel] : null;
  const stroke = 1.6 / s;

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={`/data/${dataset.id}`} onClick={() => void session.flush()} className="shrink-0 text-sm no-underline">← {dataset.name}</Link>
        <span className="min-w-0 truncate text-sm" title={item.path}>{item.name}</span>
        <Tag tone={STATUS_TONE[item.status]}>{t(`data.s_${item.status}`)}</Tag>
        <ItemPeople item={item} />
        <span className={clsx("text-xs", save === "error" ? "text-red" : "text-muted")} role="status" data-testid="kpt-save">{t(`annotate.${save}`)}</span>
        <div className="flex-1" />
        <div role="radiogroup" aria-label={t("annotate.tool")} className="flex overflow-hidden rounded-lg border border-line2">
          {(["box", "point"] as const).map((m) => (
            <button key={m} type="button" role="radio" aria-checked={mode === m} title={`${t(`kpt.mode_${m}_hint`)} (${m === "box" ? "B" : "P"})`} onClick={() => setMode(m)}
              className={clsx("h-9 px-3 text-[13px]", mode === m ? "bg-hover text-text" : "text-muted hover:text-text")} data-testid={`kpt-mode-${m}`}>{t(`kpt.mode_${m}`)}</button>
          ))}
        </div>
        <button type="button" onClick={undo} disabled={!editing.canUndo} title="Ctrl+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!editing.canRedo} title="Ctrl+Shift+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.redo")}</button>
        <Button onClick={() => void session.flush()} disabled={save === "saving"}>{t("common.save")}</Button>
        <button type="button" onClick={() => void go(data.data?.next, "done")} title="Enter" className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("annotate.mark_done")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        {strip && <Strip datasetId={item.dataset_id} walk={walk} current={item.id} onPick={(target) => void go(target)} />}
        <div className="flex min-w-0 flex-1 flex-col">
        <div ref={wrap} className="relative min-h-0 flex-1 overflow-auto bg-[#0b0d10]" data-testid="kpt-stage">
            <div className="relative m-3" style={{ width: W * s, height: H * s }}>
              <img src={video ? ann.frameUrl(item.id, frame) : ann.imageUrl(item.id)} alt={item.name} draggable={false} className="absolute inset-0 h-full w-full select-none" />
              <div ref={canvasRef} className={clsx("absolute inset-0", mode === "box" ? "cursor-crosshair" : "cursor-cell")} data-testid="kpt-canvas"
                onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => setDrag(null)}>
                <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full will-change-transform">
                  <Instances insts={insts} sel={sel} box={mode === "box"} s={s} sk={sk} edges={showEdges} names={showNames} onPoint={onPoint} onBox={onBox} onCorner={onCorner} />
                </svg>
                <svg viewBox={`0 0 ${W} ${H}`} className="pointer-events-none absolute inset-0 h-full w-full will-change-transform [&_circle]:pointer-events-auto [&_rect]:pointer-events-auto">
                  {sel != null && <Instances insts={insts} sel={sel} active={active} box={mode === "box"} s={s} sk={sk} edges={showEdges} names={showNames} onPoint={onPoint} onBox={onBox} onCorner={onCorner} />}
                  {drag?.kind === "draw" && (
                    <rect x={Math.min(drag.x, drag.cx)} y={Math.min(drag.y, drag.cy)} width={Math.abs(drag.cx - drag.x)} height={Math.abs(drag.cy - drag.y)}
                      fill="#5bd1ff22" stroke="#5bd1ff" strokeWidth={stroke} className="pointer-events-none" />
                  )}
                </svg>
              </div>
            </div>
        </div>
        {video && <FrameBar frames={frames} fps={item.fps} frame={frame} index={idx} track={selTrack ?? null} onSeek={(f) => void seek(f)} />}
        </div>
        <aside className="flex w-80 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel text-sm">
          {video && <TracksPanel index={idx} selected={selTrack} frame={frame} onSeek={(f, track) => void seek(f, track)} onChange={(to, scope) => void changeTrack(to, scope)}
            onCopy={() => void copyPrevious()} canCopy={before != null} />}
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 flex text-xs font-semibold tracking-wide text-muted uppercase">{t("kpt.instances")}<span className="num ml-auto">{insts.filter((x) => !gone(x)).length}</span></h3>
            {!insts.some((x) => !gone(x)) && <p className="m-0 text-xs text-muted">{t("kpt.no_instances")}</p>}
            <InstanceList insts={insts} sel={sel} total={K} onPick={onPick} onRemove={onRemove} />
          </section>
          {cur && sel != null && (
            <section className="border-b border-line p-3">
              <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("kpt.points_of", { n: cur.ann.track_id ?? sel + 1 })}</h3>
              <ul className="m-0 flex list-none flex-col p-0" data-testid="kpt-points">
                {points(cur.attrs).map((p, i) => (
                  <li key={i} className={clsx("flex items-center gap-1.5 rounded-md px-1 py-0.5", i === active && "bg-hover")} data-testid={`kpt-row-${i}`}>
                    <button type="button" onClick={() => setActive(i)} className="flex min-w-0 flex-1 items-center gap-1.5 text-left">
                      <span className="num w-4 text-right text-xs text-muted">{i + 1}</span>
                      <span className="h-2.5 w-2.5 shrink-0 rounded-full border border-black/40" style={{ background: kpColor(i) }} />
                      <span className="truncate">{sk.keypoints[i]}</span>
                      {p.state === "pending" && <span className="num text-[11px] text-blue">{p.conf != null ? p.conf.toFixed(2) : "?"}</span>}
                      {p.state === "manual" && <span className="text-[11px] text-accent" title={t("kpt.state_manual")}>✎</span>}
                      {p.state === "rejected" && <span className="text-[11px] text-red">{t("kpt.state_rejected")}</span>}
                    </button>
                    <button type="button" onClick={() => editAttrs(sel, (a) => toggleVisibility(a, i))} disabled={!p.v} title={t("kpt.toggle_v")}
                      className={clsx("h-6 rounded px-1.5 text-[11px]", p.v === 2 ? "bg-accent/20 text-accent" : p.v === 1 ? "bg-gold-soft text-gold" : "text-muted")} data-testid={`kpt-vis-${i}`}>
                      {t(`kpt.v${p.v}_short`)}
                    </button>
                    {p.state === "pending" ? (
                      <>
                        <button type="button" onClick={() => editAttrs(sel, (a) => acceptPoint(a, i))} title={t("kpt.accept")} className="h-6 w-6 rounded text-accent hover:bg-hover" data-testid={`kpt-accept-${i}`}>✓</button>
                        <button type="button" onClick={() => editAttrs(sel, (a) => rejectPoint(a, i))} title={t("kpt.reject")} className="h-6 w-6 rounded text-red hover:bg-hover" data-testid={`kpt-reject-${i}`}>✗</button>
                      </>
                    ) : (
                      <button type="button" onClick={() => editAttrs(sel, (a) => clearPoint(a, i))} disabled={!p.v} title={t("kpt.clear")} className="h-6 w-6 rounded text-muted hover:bg-hover disabled:opacity-30">⌫</button>
                    )}
                  </li>
                ))}
              </ul>
              <p className="mt-2 mb-0 text-xs text-muted">{t("kpt.next_point", { name: sk.keypoints[active] ?? "" })}</p>
            </section>
          )}
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 flex text-xs font-semibold tracking-wide text-muted uppercase">{t("kpt.pending")}<span className="num ml-auto" data-testid="kpt-pending-count">{pendingTotal}</span></h3>
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => acceptAll(true)} disabled={!pendingTotal}>{t("kpt.accept_all")}</Button>
              <Button variant="ghost" onClick={() => acceptAll(false)} disabled={!pendingTotal}>{t("kpt.reject_all")}</Button>
            </div>
            <p className="mt-2 mb-0 text-xs text-muted">{t("kpt.pending_hint")}</p>
          </section>
          <section className="p-3">
            <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("mask.view")}</h3>
            <label className="mb-2 flex items-center gap-2 text-[13px]">{t("mask.zoom")}
              <input type="range" min={1} max={8} step={0.25} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} aria-label={t("mask.zoom")} className="flex-1" />
              <span className="num w-9 text-right text-xs text-muted">{zoom}×</span>
            </label>
            <label className="mb-1 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={showEdges} onChange={(e) => setShowEdges(e.target.checked)} />{t("kpt.show_edges")} (E)</label>
            <label className="mb-1 flex items-center gap-2 text-[13px]"><input type="checkbox" checked={showNames} onChange={(e) => setShowNames(e.target.checked)} />{t("kpt.show_names")}</label>
            <label className="flex items-center gap-2 text-[13px]"><input type="checkbox" checked={strip} onChange={(e) => setStrip(e.target.checked)} />{t("annotate.toggle_strip")}</label>
            <p className="mt-3 mb-0 text-xs leading-relaxed text-muted">{t("kpt.keys")}</p>
            {video && <p className="mt-2 mb-0 text-xs leading-relaxed text-muted">{t("kpt.keys_video")}</p>}
            <p className="mt-2 mb-0 text-xs leading-relaxed text-muted">{t("kpt.visibility_rule")}</p>
            {message && <p role="status" className="mt-2 mb-0 text-xs text-gold">{message}</p>}
          </section>
        </aside>
      </div>
    </div>
  );
}
