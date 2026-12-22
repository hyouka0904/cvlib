import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Strip } from "../components/ItemStrip";
import { Button, ErrorBox, Loading, Tag } from "../components/ui";
import { ann, STATUS_TONE, type Ann, type DatasetInfo, type Item, type ItemStatus } from "../lib/annotate";
import {
  acceptPoint, attrsOf, blankAttrs, clearPoint, kpColor, nextFree, pendingPoints, points, rejectPoint, resolveAll, setPoint, toggleVisibility,
  usable, type KpAttrs,
} from "../lib/keypoints";
import { typesText } from "./MaskAnnotate";

const HISTORY = 50;
const MIN_BOX = 2;
type SaveState = "saved" | "dirty" | "saving" | "error";
type Mode = "point" | "box";
type Drag =
  | { kind: "draw"; x: number; y: number; cx: number; cy: number }
  | { kind: "point"; inst: number; i: number; moved: boolean }
  | { kind: "corner"; inst: number; corner: number; geom: number[] }
  | { kind: "move"; inst: number; x: number; y: number; geom: number[]; moved: boolean };

/** Where a moved box may start: inside the image, or (a box larger than the image, e.g. imported) still covering it. */
export function clampMove(start: number, size: number, extent: number): number {
  const lo = Math.min(0, extent - size), hi = Math.max(0, extent - size);
  return Math.min(Math.max(start, lo), hi);
}

/** One instance as edited here: the box and the per-point attributes (other attributes ride along). */
interface Inst { ann: Ann; attrs: KpAttrs }

/** The keypoint annotator: instance boxes with the skeleton's points, placed and dragged in order; per-point
 * visibility (visible / occluded / unlabelled) and per-point review of predicted (pending) points. */
export function KeypointAnnotate({ id, status, dataset }: { id: number; status?: string; dataset: DatasetInfo }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const label = dataset.project.labels[0];
  const sk = label?.skeleton ?? { keypoints: [], edges: [], flip_pairs: [] };
  const K = sk.keypoints.length;

  const data = useQuery({ queryKey: ["ann", "item", id, status], queryFn: () => ann.item(id, status), staleTime: 0, gcTime: 0 });
  const [item, setItem] = useState<Item | null>(null);
  const [insts, setInsts] = useState<Inst[]>([]);
  const [others, setOthers] = useState<Ann[]>([]); // annotations this editor does not show (kept as they are)
  const [past, setPast] = useState<Inst[][]>([]);
  const [future, setFuture] = useState<Inst[][]>([]);
  const [sel, setSel] = useState<number | null>(null);
  const [active, setActive] = useState<number>(0);
  const [mode, setMode] = useState<Mode>("box");
  const [save, setSave] = useState<SaveState>("saved");
  const [dirty, setDirty] = useState(false);
  const [message, setMessage] = useState("");
  const [zoom, setZoom] = useState(1);
  const [showEdges, setShowEdges] = useState(true);
  const [showNames, setShowNames] = useState(false);
  const [strip, setStrip] = useState(true);
  const [drag, setDrag] = useState<Drag | null>(null);

  const latest = useRef({ insts, others, dirty, item });
  latest.current = { insts, others, dirty, item };

  const toAnns = (list: Inst[], rest: Ann[]): Ann[] => [
    ...rest, ...list.map(({ ann: a, attrs }) => ({ ...a, attributes: { ...a.attributes, ...attrs } })),
  ];

  /** Saves run one at a time, in order; each saves the instances as they were when it was asked for. */
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const flush = useCallback((statusChange?: ItemStatus): Promise<boolean> => {
    const snap = latest.current;
    const run = async (): Promise<boolean> => {
      const { insts: list, others: rest, dirty: d, item: it } = snap;
      if (!it || (!d && !statusChange)) return true;
      if (latest.current.item?.id === it.id) setSave("saving");
      try {
        const st = statusChange ?? (it.status === "unlabeled" && list.length ? "in_progress" : undefined);
        const res = await ann.save(it.id, toAnns(list, rest), st);
        if (latest.current.item?.id === it.id) {
          setItem(res.item);
          if (latest.current.insts === list) { setDirty(false); setSave("saved"); } else setSave("dirty");
        }
        void qc.invalidateQueries({ queryKey: ["ann", "items"] });
        void qc.invalidateQueries({ queryKey: ["ann", "dataset"] });
        void qc.invalidateQueries({ queryKey: ["ann", "stats"] });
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
  }, [qc]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!data.data) return;
    const it = data.data.item;
    if (latest.current.item && latest.current.item.id !== it.id) void flush();
    const kp = data.data.annotations.filter((a) => a.shape_type === "keypoints");
    const list = kp.map((a) => ({ ann: a, attrs: attrsOf(a, K) }));
    const rest = data.data.annotations.filter((a) => a.shape_type !== "keypoints");
    latest.current = { insts: list, others: rest, dirty: false, item: it };
    setItem(it); setInsts(list); setOthers(rest); setPast([]); setFuture([]); setDirty(false); setSave("saved");
    setSel(list.length ? 0 : null);
    setActive(list.length ? nextFree(list[0].attrs) ?? 0 : 0);
    setMode(list.length ? "point" : "box");
    setMessage("");
  }, [data.data]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!dirty) return;
    const h = window.setTimeout(() => void flush(), 1200);
    return () => window.clearTimeout(h);
  }, [dirty, insts, flush]);
  useEffect(() => () => { void flush(); }, [flush]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (latest.current.dirty) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  const go = useCallback(async (target: number | null | undefined, statusChange?: ItemStatus) => {
    const ok = await flush(statusChange);
    if (!ok) return;
    if (target != null) navigate(`/annotate/${target}${status ? `?status=${status}` : ""}`);
    else if (statusChange) setMessage(t("annotate.end"));
  }, [flush, navigate, status, t]);

  /** Commit a new list of instances (``record`` false: a drag in progress, recorded once at its start). */
  const edit = useCallback((next: Inst[], record = true) => {
    if (record) { setPast((p) => [...p.slice(-(HISTORY - 1)), latest.current.insts]); setFuture([]); }
    setInsts(next); setDirty(true); setSave("dirty");
  }, []);
  const editAttrs = (inst: number, f: (a: KpAttrs) => KpAttrs, record = true) => {
    const cur = latest.current.insts;
    const nextA = f(cur[inst].attrs);
    if (nextA === cur[inst].attrs) return;
    edit(cur.map((x, j) => (j === inst ? { ...x, attrs: nextA } : x)), record);
  };
  const undo = () => {
    if (!past.length) return;
    setFuture((f) => [insts, ...f]); setInsts(past[past.length - 1]); setPast((p) => p.slice(0, -1)); setDirty(true); setSave("dirty");
    setSel((s) => (s != null && s < past[past.length - 1].length ? s : null));
  };
  const redo = () => {
    if (!future.length) return;
    setPast((p) => [...p, insts]); setInsts(future[0]); setFuture((f) => f.slice(1)); setDirty(true); setSave("dirty");
  };

  const removeInst = (i: number) => { edit(insts.filter((_, j) => j !== i)); setSel(null); };
  const acceptAll = (accept: boolean) => edit(insts.map((x) => ({ ...x, attrs: resolveAll(x.attrs, accept) })));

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
  const svgRef = useRef<SVGSVGElement>(null);
  const toImage = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = svgRef.current!.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left) / s, 0), W), Math.min(Math.max((e.clientY - r.top) / s, 0), H)];
  };

  const placeActive = (x: number, y: number) => {
    if (sel == null || !insts[sel]) return;
    const nextA = setPoint(insts[sel].attrs, active, x, y);
    editAttrs(sel, () => nextA);
    setActive(nextFree(nextA, active) ?? active);
  };

  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    if (e.button !== 0 || !item) return;
    const [x, y] = toImage(e);
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    if (mode === "box" || sel == null) { setDrag({ kind: "draw", x, y, cx: x, cy: y }); return; }
    placeActive(x, y);
  };
  const startPoint = (e: RPointerEvent, inst: number, i: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    svgRef.current?.setPointerCapture(e.pointerId);
    setSel(inst); setActive(i); setMode("point");
    setPast((p) => [...p.slice(-(HISTORY - 1)), insts]); setFuture([]);
    setDrag({ kind: "point", inst, i, moved: false });
  };
  const startCorner = (e: RPointerEvent, inst: number, corner: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    svgRef.current?.setPointerCapture(e.pointerId);
    setPast((p) => [...p.slice(-(HISTORY - 1)), insts]); setFuture([]);
    setDrag({ kind: "corner", inst, corner, geom: [...insts[inst].ann.geometry] });
  };
  const startMove = (e: RPointerEvent, inst: number) => {
    if (e.button !== 0 || mode !== "box") return; // in point mode a click inside a box places the point
    e.stopPropagation();
    svgRef.current?.setPointerCapture(e.pointerId);
    const [x, y] = toImage(e);
    setSel(inst);
    setPast((p) => [...p.slice(-(HISTORY - 1)), insts]); setFuture([]);
    setDrag({ kind: "move", inst, x, y, geom: [...insts[inst].ann.geometry], moved: false });
  };
  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    if (!drag) return;
    const [x, y] = toImage(e);
    if (drag.kind === "draw") setDrag({ ...drag, cx: x, cy: y });
    else if (drag.kind === "point") {
      editAttrs(drag.inst, (a) => setPoint(a, drag.i, x, y), false);
      if (!drag.moved) setDrag({ ...drag, moved: true });
    } else if (drag.kind === "corner") {
      const [gx, gy, gw, gh] = drag.geom;
      const xs = drag.corner % 2 === 0 ? [x, gx + gw] : [gx, x];
      const ys = drag.corner < 2 ? [y, gy + gh] : [gy, y];
      // never thinner than MIN_BOX: the server refuses a box without width or height, and every save would fail
      const g = [Math.min(...xs), Math.min(...ys), Math.max(Math.abs(xs[1] - xs[0]), MIN_BOX), Math.max(Math.abs(ys[1] - ys[0]), MIN_BOX)]
        .map((v) => Math.round(v * 100) / 100);
      edit(insts.map((it, j) => (j === drag.inst ? { ...it, ann: { ...it.ann, geometry: g } } : it)), false);
    } else if (drag.kind === "move") {
      const [gx, gy, gw, gh] = drag.geom;
      const dx = x - drag.x, dy = y - drag.y;
      const g = [clampMove(gx + dx, gw, W), clampMove(gy + dy, gh, H), gw, gh].map((v) => Math.round(v * 100) / 100);
      edit(insts.map((it, j) => (j === drag.inst ? { ...it, ann: { ...it.ann, geometry: g } } : it)), false);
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
        };
        edit([...insts, { ann: a, attrs: blankAttrs(K) }]);
        setSel(insts.length); setActive(0); setMode("point");
      }
    } else if (drag.kind === "point" && !drag.moved) {
      setPast((p) => p.slice(0, -1)); // a click selects the point; nothing changed
    }
    setDrag(null);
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
    if (e.key === "Enter") { e.preventDefault(); void go(data.data?.next, e.shiftKey ? "reviewed" : "done"); return; }
    if (k === "b") { setMode("box"); return; }
    if (k === "p") { setMode("point"); return; }
    if (k === "e") { setShowEdges((v) => !v); return; }
    if (k === "d" || e.key === "ArrowRight") { void go(data.data?.next); return; }
    if (k === "s" || e.key === "ArrowLeft") { void go(data.data?.prev); return; }
    if (e.key === "Tab" && insts.length) {
      e.preventDefault();
      const n = sel == null ? 0 : (sel + (e.shiftKey ? insts.length - 1 : 1)) % insts.length;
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

  const commands = useMemo<PaletteItem[]>(() => {
    const g = t("annotate.title");
    return [
      { id: "kp:done", group: g, label: t("annotate.mark_done"), hint: "Enter", run: () => void go(data.data?.next, "done") },
      { id: "kp:accept", group: g, label: t("kpt.accept_all"), hint: "Shift+A", run: () => acceptAll(true) },
      { id: "kp:reject", group: g, label: t("kpt.reject_all"), run: () => acceptAll(false) },
      { id: "kp:back", group: g, label: t("annotate.back"), run: () => void flush().then(() => navigate(`/data/${dataset.id}`)) },
    ];
  }, [t, data.data, insts]); // eslint-disable-line react-hooks/exhaustive-deps
  usePageCommands("annotate", commands);

  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (!item) return <div className="p-6"><Loading /></div>;
  if (!K) return <div className="p-6"><ErrorBox error={new Error(t("kpt.no_skeleton"))} /></div>;

  const pendingTotal = insts.reduce((n, x) => n + pendingPoints(x.attrs), 0);
  const cur = sel != null ? insts[sel] : null;
  const r = 4 / s, stroke = 1.6 / s;

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={`/data/${dataset.id}`} onClick={() => void flush()} className="shrink-0 text-sm no-underline">← {dataset.name}</Link>
        <span className="min-w-0 truncate text-sm" title={item.path}>{item.name}</span>
        <Tag tone={STATUS_TONE[item.status]}>{t(`data.s_${item.status}`)}</Tag>
        <span className={clsx("text-xs", save === "error" ? "text-red" : "text-muted")} role="status" data-testid="kpt-save">{t(`annotate.${save}`)}</span>
        <div className="flex-1" />
        <div role="radiogroup" aria-label={t("annotate.tool")} className="flex overflow-hidden rounded-lg border border-line2">
          {(["box", "point"] as const).map((m) => (
            <button key={m} type="button" role="radio" aria-checked={mode === m} title={`${t(`kpt.mode_${m}_hint`)} (${m === "box" ? "B" : "P"})`} onClick={() => setMode(m)}
              className={clsx("h-9 px-3 text-[13px]", mode === m ? "bg-hover text-text" : "text-muted hover:text-text")} data-testid={`kpt-mode-${m}`}>{t(`kpt.mode_${m}`)}</button>
          ))}
        </div>
        <button type="button" onClick={undo} disabled={!past.length} title="Ctrl+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!future.length} title="Ctrl+Shift+Z" className="h-9 rounded-lg px-2 text-sm text-muted hover:bg-hover disabled:opacity-40">{t("annotate.redo")}</button>
        <Button onClick={() => void flush()} disabled={save === "saving"}>{t("common.save")}</Button>
        <button type="button" onClick={() => void go(data.data?.next, "done")} title="Enter" className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("annotate.mark_done")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        {strip && <Strip datasetId={item.dataset_id} status={status} current={item.id} onPick={(target) => void go(target)} />}
        <div ref={wrap} className="relative min-w-0 flex-1 overflow-auto bg-[#0b0d10]" data-testid="kpt-stage">
          {item.kind === "video" ? <p className="p-6 text-sm text-muted">{t("kpt.video")}</p> : (
            <div className="relative m-3" style={{ width: W * s, height: H * s }}>
              <img src={ann.imageUrl(item.id)} alt={item.name} draggable={false} className="absolute inset-0 h-full w-full select-none" />
              <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className={clsx("absolute inset-0 h-full w-full", mode === "box" ? "cursor-crosshair" : "cursor-cell")} data-testid="kpt-canvas"
                onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => setDrag(null)}>
                {insts.map((it, n) => {
                  const [gx, gy, gw, gh] = it.ann.geometry;
                  const pts = points(it.attrs);
                  const on = n === sel;
                  return (
                    <g key={n} data-testid="kpt-instance" opacity={sel == null || on ? 1 : 0.55}>
                      <rect x={gx} y={gy} width={gw} height={gh} fill={on ? "#5bd1ff14" : "transparent"} stroke={on ? "#5bd1ff" : "#9aa4b2"} strokeWidth={stroke}
                        strokeDasharray={usable(it.attrs) ? undefined : `${4 / s}`} onPointerDown={(e) => startMove(e, n)} style={{ cursor: mode === "box" ? "move" : undefined }} />
                      <text x={gx + 2 / s} y={gy - 3 / s} fontSize={11 / s} fill={on ? "#5bd1ff" : "#9aa4b2"} className="pointer-events-none select-none">#{n + 1}</text>
                      {showEdges && sk.edges.map(([a, b], j) => (pts[a]?.v && pts[b]?.v ? (
                        <line key={j} x1={pts[a].x} y1={pts[a].y} x2={pts[b].x} y2={pts[b].y} stroke={kpColor(a)} strokeWidth={stroke}
                          strokeDasharray={pts[a].state === "pending" || pts[b].state === "pending" ? `${3 / s}` : undefined} opacity={0.85} className="pointer-events-none" />
                      ) : null))}
                      {pts.map((p, i) => (p.v ? (
                        <g key={i} data-testid={`kpt-point-${n}-${i}`} data-v={p.v} data-state={p.state}>
                          <circle cx={p.x} cy={p.y} r={(on && i === active ? 1.6 : 1) * r}
                            fill={p.v === 2 && p.state !== "pending" ? kpColor(i) : "#0b0d10"} stroke={p.state === "pending" ? "#5bd1ff" : kpColor(i)}
                            strokeWidth={(p.state === "pending" ? 2 : 1.6) / s} strokeDasharray={p.state === "pending" ? `${2 / s}` : undefined}
                            style={{ cursor: "grab" }} onPointerDown={(e) => startPoint(e, n, i)}>
                            <title>{`${i + 1}. ${sk.keypoints[i]} · ${t(`kpt.v${p.v}`)}${p.state ? ` · ${t(`kpt.state_${p.state}`)}` : ""}${p.conf != null ? ` · ${p.conf.toFixed(2)}` : ""}`}</title>
                          </circle>
                          {(showNames || (on && i === active)) && <text x={p.x + 5 / s} y={p.y - 4 / s} fontSize={10 / s} fill="#fff" stroke="#000" strokeWidth={0.4 / s} className="pointer-events-none select-none">{sk.keypoints[i]}</text>}
                        </g>
                      ) : null))}
                      {on && mode === "box" && [0, 1, 2, 3].map((c) => (
                        <rect key={c} x={(c % 2 ? gx + gw : gx) - 4 / s} y={(c < 2 ? gy : gy + gh) - 4 / s} width={8 / s} height={8 / s} fill="#5bd1ff"
                          style={{ cursor: c === 0 || c === 3 ? "nwse-resize" : "nesw-resize" }} onPointerDown={(e) => startCorner(e, n, c)} data-testid={`kpt-corner-${c}`} />
                      ))}
                    </g>
                  );
                })}
                {drag?.kind === "draw" && (
                  <rect x={Math.min(drag.x, drag.cx)} y={Math.min(drag.y, drag.cy)} width={Math.abs(drag.cx - drag.x)} height={Math.abs(drag.cy - drag.y)}
                    fill="#5bd1ff22" stroke="#5bd1ff" strokeWidth={stroke} className="pointer-events-none" />
                )}
              </svg>
            </div>
          )}
        </div>
        <aside className="flex w-80 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel text-sm">
          <section className="border-b border-line p-3">
            <h3 className="mt-0 mb-2 flex text-xs font-semibold tracking-wide text-muted uppercase">{t("kpt.instances")}<span className="num ml-auto">{insts.length}</span></h3>
            {!insts.length && <p className="m-0 text-xs text-muted">{t("kpt.no_instances")}</p>}
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0" data-testid="kpt-instances">
              {insts.map((it, n) => {
                const placed = points(it.attrs).filter((p) => p.v).length, pend = pendingPoints(it.attrs);
                return (
                  <li key={n} className="flex items-center gap-1">
                    <button type="button" onClick={() => { setSel(n); setMode("point"); setActive(nextFree(it.attrs) ?? 0); }}
                      className={clsx("flex h-8 flex-1 items-center gap-2 rounded-md px-2 text-left", sel === n ? "bg-hover" : "hover:bg-hover/60")}>
                      <span>#{n + 1}</span>
                      <span className="num text-xs text-muted">{placed}/{K}</span>
                      {pend > 0 && <Tag tone="blue">{pend}?</Tag>}
                      {!usable(it.attrs) && <span className="text-xs text-gold">{t("kpt.not_usable")}</span>}
                    </button>
                    <button type="button" onClick={() => removeInst(n)} aria-label={t("kpt.delete_instance", { n: n + 1 })} className="h-8 w-8 rounded-md text-muted hover:bg-hover">×</button>
                  </li>
                );
              })}
            </ul>
          </section>
          {cur && sel != null && (
            <section className="border-b border-line p-3">
              <h3 className="mt-0 mb-2 text-xs font-semibold tracking-wide text-muted uppercase">{t("kpt.points_of", { n: sel + 1 })}</h3>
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
            <p className="mt-2 mb-0 text-xs leading-relaxed text-muted">{t("kpt.visibility_rule")}</p>
            {message && <p role="status" className="mt-2 mb-0 text-xs text-gold">{message}</p>}
          </section>
        </aside>
      </div>
    </div>
  );
}
