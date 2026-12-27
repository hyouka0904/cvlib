import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent, type ReactNode, type Ref } from "react";
import { flushSync } from "react-dom";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { CutsLane, CutsPanel, type Mark } from "../components/Cuts";
import { Modal } from "../components/Modal";
import { ItemPeople } from "../components/PeoplePanel";
import { Button, ErrorBox, Loading, Tag, compactCls } from "../components/ui";
import { about, ann, chooseClass, imageClass, oneClass, queueOf, rejectPendingClass, STATUS_TONE, type Ann, type AssistShape, type Item, type ItemStatus, type Label, type TagDef } from "../lib/annotate";
import { adopt, inConflict, loadTheirs, Superseded } from "../lib/conflict";
import {
  accept, commit, fromCorners, handlePoint, HANDLES, hitTest, initHistory, insertVertex, isShape, midpoints, MIN_BOX, moveBox, movePolygon,
  GOOD_TAG, markGood, moveRotated, newBox, newPolygon, newShape, normAngle, polygonArea, redo, rejectAll, rejected, removeVertex, resizeBox, resizeRotated, rotatedCorners,
  rotatedHandle, setVertex, shapeBox, toggleTag, turnHandle, turnTo, undo, withDefect,
  type Box, type Handle, type History,
} from "../lib/editor";
import { acceptCuts, addCut, canFinish, cutsOf, isCut, labelCut, moveCut, nextEdge, rejectCuts, removeCut } from "../lib/cuts";
import { trackColor } from "../lib/tracking";
import { Strip } from "../components/ItemStrip";
import { typesText } from "../components/MaskStage";
import { KeypointAnnotate } from "./KeypointAnnotate";
import { MaskAnnotate } from "./MaskAnnotate";
import { VideoMaskAnnotate } from "./VideoMaskAnnotate";
import {
  coverage, deleteRange, endTrack, flagFrames, fmtTime, isOutside, keyFrames, mergeTracks, nextFlag, nextTrackId, relabelTrack, removeKey, removeTrack,
  reviewTrack, setKey, setTrackId, shapesAt, splitTrack, swapFrom, TrackConflict, trackTrail, tracks, trackSpans,
  type Shown,
} from "../lib/video";

type Drag =
  | { kind: "draw"; x: number; y: number }
  | { kind: "move"; index: number; x: number; y: number; geom: number[]; shape: Ann["shape_type"]; moved: boolean }
  | { kind: "resize"; index: number; handle: Handle; box: Box }
  | { kind: "side"; index: number; handle: Handle; geom: number[] } // of a rotated box
  | { kind: "turn"; index: number; geom: number[] }
  | { kind: "ask"; x: number; y: number }
  | { kind: "vertex"; index: number; vi: number; geom: number[]; moved: boolean }
  | { kind: "pan"; cx: number; cy: number; ox: number; oy: number };

interface View { s: number; ox: number; oy: number }
type SaveState = "saved" | "dirty" | "saving" | "error";
type Tool = "rotated" | "box" | "polygon" | "smart";
interface Prompt { clicks: [number, number, number][]; box: number[] | null; key: string | null; busy: boolean }
const TOOL_KEYS: Record<Tool, string> = { rotated: "R", box: "B", polygon: "G", smart: "S" };
/** The tools of a project's task, the first one being the usual one, and the shapes a click with the smart tool can make. */
const TOOLS: Record<string, readonly Tool[]> = { rotated: ["rotated", "smart"], ocr: ["rotated", "polygon", "box", "smart"], anomaly: ["polygon", "box", "smart"] };
const SMART: Record<string, readonly AssistShape[]> = { rotated: ["rotated_box"], ocr: ["rotated_box"], anomaly: ["polygon"] };
const SMART_KEY = "cvlib.annotate.smart";
const TOOL_KEY = "cvlib.annotate.tool";
const TRACK_VIEW_KEY = "cvlib.annotate.trackview";
interface TrackView { ids: boolean; byTrack: boolean; trails: boolean; trail: number }
const TRACK_VIEW: TrackView = { ids: true, byTrack: true, trails: false, trail: 30 };
function loadTrackView(): TrackView {
  try { return { ...TRACK_VIEW, ...JSON.parse(localStorage.getItem(TRACK_VIEW_KEY) ?? "{}") }; } catch { return TRACK_VIEW; }
}

/** The annotation page: the pixel mask editor for semantic segmentation projects, shapes and tags otherwise. */
export function Annotate() {
  const id = Number(useParams().id);
  const [params] = useSearchParams();
  const walk = queueOf(params);
  // only to learn the dataset: frame 0 alone, as a video can hold thousands of annotations
  const data = useQuery({ queryKey: ["ann", "item-dataset", id], queryFn: () => ann.item(id, undefined, 0) });
  const dsId = data.data?.item.dataset_id;
  const ds = useQuery({ queryKey: ["ann", "dataset", dsId], queryFn: () => ann.dataset(dsId!), enabled: dsId != null });
  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (ds.error) return <div className="p-6"><ErrorBox error={ds.error} onRetry={() => ds.refetch()} /></div>;
  if (!ds.data) return <div className="p-6"><Loading /></div>;
  if (ds.data.project.task === "semantic_seg" || ds.data.project.task === "panoptic") return <MaskAnnotate id={id} walk={walk} dataset={ds.data} />;
  if (ds.data.project.task === "vos") return <VideoMaskAnnotate id={id} walk={walk} dataset={ds.data} />;
  if (ds.data.project.task === "keypoint") return <KeypointAnnotate id={id} walk={walk} dataset={ds.data} />;
  return <ShapeAnnotate />;
}

function ShapeAnnotate() {
  const { t } = useTranslation();
  const id = Number(useParams().id);
  const [params] = useSearchParams();
  const walk = queueOf(params);
  const navigate = useNavigate();
  const qc = useQueryClient();

  const data = useQuery({ queryKey: ["ann", "item", id, walk], queryFn: () => ann.item(id, walk), staleTime: 0, gcTime: 0, refetchOnReconnect: false });
  const dsId = data.data?.item.dataset_id;
  const ds = useQuery({ queryKey: ["ann", "dataset", dsId], queryFn: () => ann.dataset(dsId!), enabled: dsId != null });
  const labels = useMemo(() => ds.data?.project.labels ?? [], [ds.data]);
  const tags = useMemo(() => ds.data?.project.tags ?? [], [ds.data]);
  const labelById = useMemo(() => new Map(labels.map((l) => [l.id, l])), [labels]);
  const task = ds.data?.project.task ?? "detect";
  const classify = oneClass(task), ocr = task === "ocr", anomaly = task === "anomaly";

  const [hist, setHist] = useState<History>(initHistory([]));
  const [item, setItem] = useState<Item | null>(null);
  const [selKey, setSelKey] = useState<string | null>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [mark, setMark] = useState<Mark | null>(null); // video classification: the stretch being marked,
  const [cut, setCut] = useState<number | null>(null); // and the first frame of the chosen one
  const [current, setCurrent] = useState<number | null>(null); // label for new boxes
  const [showPending, setShowPending] = useState(true);
  const [save, setSave] = useState<SaveState>("saved");
  const [message, setMessage] = useState("");
  const [strip, setStrip] = useState(true);
  const [trackView, setTrackViewState] = useState<TrackView>(loadTrackView);
  const setTrackView = (patch: Partial<TrackView>) => setTrackViewState((v) => {
    const next = { ...v, ...patch };
    localStorage.setItem(TRACK_VIEW_KEY, JSON.stringify(next));
    return next;
  });
  const loadedFor = useRef<number | null>(null);
  const [again, setAgain] = useState(0); // the item was loaded a second time, with the labels of somebody else

  // load the item into the editor (once per item)
  useEffect(() => {
    const d = data.data;
    if (d && loadedFor.current !== d.item.id) {
      // another item opened without go() (browser back / forward): save the edit of the one it replaces
      if (pendingSave.current) void flushRef.current();
      adopt(d.item.id, d.version);
      loadedFor.current = d.item.id;
      setHist(initHistory(d.annotations));
      setItem(d.item);
      setSelKey(null);
      setFrame(0);
      setPlaying(false);
      setMark(null);
      setCut(null);
      setSave("saved");
      setMessage("");
    }
  }, [data.data, again]);
  useEffect(() => {
    // also when the label in use was removed from the project meanwhile
    if (labels.length && (current == null || !labels.some((l) => l.id === current))) setCurrent(labels[0].id);
  }, [labels, current]);

  // ------------------------------------------------------------------ saving
  const pendingSave = useRef<{ id: number; anns: Ann[]; status?: ItemStatus } | null>(null);
  const timer = useRef<number | undefined>(undefined);
  /** Saves run one at a time, in order: two requests in flight could reach the server in the other order and
   * leave the older annotations stored. Each run takes the newest pending edit when its turn comes. */
  const queue = useRef<Promise<boolean>>(Promise.resolve(true));
  const flush = useCallback((statusChange?: ItemStatus): Promise<boolean> => {
    window.clearTimeout(timer.current);
    const fallback: { id: number; anns: Ann[]; status?: ItemStatus } | null = statusChange && item ? { id: item.id, anns: hist.present } : null;
    const run = async (): Promise<boolean> => {
      const job = pendingSave.current ?? fallback;
      pendingSave.current = null;
      if (!job) return true;
      setSave("saving");
      try {
        const res = await ann.save(job.id, job.anns, statusChange ?? job.status);
        if (res.item.id === loadedFor.current) setItem(res.item);
        setSave(pendingSave.current ? "dirty" : "saved"); // an edit made meanwhile is still to be saved
        void qc.invalidateQueries({ queryKey: ["ann", "items"] });
        return true;
      } catch (e) {
        if (e instanceof Superseded) {
          // an edit made while this save was on its way was made on the old version too
          if ((pendingSave.current as { id: number } | null)?.id === job.id) pendingSave.current = null;
          if (loadedFor.current === job.id) { // else its page is gone
            await loadTheirs(async () => {
              await reload.current();
              loadedFor.current = null;
              flushSync(() => setAgain((n) => n + 1));
            });
          }
          return false;
        }
        // keep the unsaved edit queued (unless a newer one replaced it) so leaving warns and the next save retries
        pendingSave.current ??= { id: job.id, anns: job.anns, status: statusChange ?? job.status };
        setSave("error");
        setMessage((e as Error).message);
        return false;
      }
    };
    const p = queue.current.then(run, run);
    queue.current = p.catch(() => false);
    return p;
  }, [item, hist.present, qc]);

  const update = useCallback((fn: (anns: Ann[]) => Ann[]) => {
    setHist((h) => {
      const next = fn(h.present);
      if (next === h.present) return h;
      if (loadedFor.current != null) {
        pendingSave.current = { id: loadedFor.current, anns: next };
        setSave("dirty");
        window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => void flushRef.current(), 700);
      }
      return commit(h, next);
    });
  }, []);
  const reload = useRef<() => Promise<unknown>>(data.refetch);
  reload.current = data.refetch;
  const flushRef = useRef(flush);
  flushRef.current = flush;
  useEffect(() => () => { void flushRef.current(); }, []);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (pendingSave.current) { e.preventDefault(); } };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  const history = (fn: (h: History) => History) => {
    forget(); // the clicks no longer say what the shape is
    setHist((h) => {
      const next = fn(h);
      if (next !== h && loadedFor.current != null) {
        pendingSave.current = { id: loadedFor.current, anns: next.present };
        setSave("dirty");
        window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => void flushRef.current(), 700);
      }
      return next;
    });
    setSelKey(null);
  };

  const go = useCallback(async (target: number | null | undefined, statusChange?: ItemStatus) => {
    const ok = await flush(statusChange);
    if (!ok) return;
    if (target) navigate(`/annotate/${target}${walk ? `?${walk}` : ""}`);
    else if (statusChange) setMessage(t("annotate.end"));
  }, [flush, navigate, walk, t]);
  const prev = data.data?.prev, next = data.data?.next;
  // predictions nobody accepted or rejected are not trained on: finishing over them asks what they are (an error analysis
  // leaves its false positives, flagged ``fp``, on finished images: they are no question)
  const [asking, setAsking] = useState<ItemStatus | null>(null);
  const waiting = classify && !hist.present.some(isCut) ? 0 : hist.present.filter((a) => a.status === "pending" && a.flag !== "fp").length;
  const finish = (s: ItemStatus) => { if (waiting) setAsking(s); else void go(next, s); };
  const finishWith = (settle: () => void) => {
    const s = asking;
    flushSync(() => { settle(); setAsking(null); }); // the edit is queued before it is saved
    if (s) void go(next, s);
  };

  // ------------------------------------------------------------------ canvas
  const anns = hist.present;
  const video = item?.kind === "video";
  const frames = item?.frames ?? 0;
  // what the canvas shows: an image's shapes, or a video frame's (keyframes and interpolated ones)
  const byTrack = useMemo(() => tracks(anns), [anns]);
  const shown = useMemo<Shown[]>(() => (video ? shapesAt(anns, frame, byTrack)
    : anns.map((a, i) => ({ ann: a, index: i, key: `i:${i}` })).filter((x) => x.ann.shape_type !== "tag")), [anns, frame, video, byTrack]);
  const sel = shown.findIndex((x) => x.key === selKey);
  const setSel = (i: number) => setSelKey(i >= 0 ? shown[i]?.key ?? null : null);
  const shownAnns = useMemo(() => shown.map((x) => x.ann), [shown]);
  const boxVisible = useCallback((a: Ann) => isShape(a) && (showPending || a.status !== "pending"), [showPending]);
  const tools = TOOLS[task] ?? (["box", "polygon", "smart"] as const);
  const [chosen, setToolState] = useState<Tool | null>(() => localStorage.getItem(TOOL_KEY) as Tool | null);
  const tool = chosen && tools.includes(chosen) ? chosen : tools[0];
  const smartShapes = SMART[task] ?? (["bbox", "polygon"] as const);
  const [smartShape, setSmartShape] = useState<AssistShape>(() => (localStorage.getItem(SMART_KEY) === "polygon" ? "polygon" : "bbox"));
  const smartAs = smartShapes.includes(smartShape) ? smartShape : smartShapes[0];
  // the smart tool: the clicks and box that made the shape ``key``, which more clicks refine
  const [prompt, setPrompt] = useState<Prompt | null>(null);
  const asked = useRef(0);
  const dropped = useRef(0); // answers to questions up to this one are not wanted any more
  const forget = () => { dropped.current = asked.current; setPrompt(null); };
  useEffect(forget, [item?.id, frame]);
  const [poly, setPoly] = useState<number[] | null>(null); // the polygon being drawn
  const setTool = (v: Tool) => { setToolState(v); setPoly(null); setDrag(null); setDraft(null); forget(); localStorage.setItem(TOOL_KEY, v); };
  const textRef = useRef<HTMLInputElement>(null);
  const wrap = useRef<HTMLDivElement | null>(null);
  const [wrapEl, setWrapEl] = useState<HTMLDivElement | null>(null); // the canvas mounts after the data loads
  const wrapRef = useCallback((el: HTMLDivElement | null) => { wrap.current = el; setWrapEl(el); }, []);
  const [view, setView] = useState<View>({ s: 1, ox: 0, oy: 0 });
  const [drag, setDrag] = useState<Drag | null>(null);
  const [draft, setDraft] = useState<number[] | null>(null);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const space = useRef(false);
  const spaceUsed = useRef(false); // to move the view
  const W = item?.width || 1, H = item?.height || 1;

  const fit = useCallback(() => {
    const el = wrap.current;
    if (!el || !item || !el.clientWidth) return;
    const s = Math.min(el.clientWidth / W, el.clientHeight / H) * 0.96;
    setView({ s, ox: (el.clientWidth - W * s) / 2, oy: (el.clientHeight - H * s) / 2 });
  }, [item, W, H]);
  useEffect(() => { fit(); }, [fit, wrapEl, item?.id]);
  useEffect(() => {
    if (!wrapEl) return;
    const ro = new ResizeObserver(() => fit());
    ro.observe(wrapEl);
    return () => ro.disconnect();
  }, [fit, wrapEl]);

  const toImage = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = wrap.current!.getBoundingClientRect();
    return [(e.clientX - r.left - view.ox) / view.s, (e.clientY - r.top - view.oy) / view.s];
  };

  const onWheel = (e: React.WheelEvent) => {
    const r = wrap.current!.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const k = Math.exp(-e.deltaY * 0.0015);
    setView((v) => {
      const s = Math.min(40, Math.max(0.05, v.s * k));
      return { s, ox: mx - ((mx - v.ox) / v.s) * s, oy: my - ((my - v.oy) / v.s) * s };
    });
  };

  const handleSize = 7 / view.s;
  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    if (!item) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    if (!classify && tool === "smart" && !space.current && (e.button === 2 || (e.button === 0 && e.altKey))) { // leave this part out
      const [x, y] = toImage(e);
      if (refining) ask([...refining.clicks, [x, y, 0]], refining.box, refining);
      return;
    }
    if (space.current) spaceUsed.current = true;
    if (e.button === 1 || e.button === 2 || space.current || classify) { // a classification image is only looked at
      setDrag({ kind: "pan", cx: e.clientX, cy: e.clientY, ox: view.ox, oy: view.oy });
      return;
    }
    const [x, y] = toImage(e);
    const near = (px: number, py: number) => Math.abs(px - x) <= handleSize && Math.abs(py - y) <= handleSize;
    if (poly) { // placing points: close on the first one
      if (poly.length >= 6 && near(poly[0], poly[1])) closePolygon(poly);
      else {
        const next = [...poly, Math.min(W, Math.max(0, x)), Math.min(H, Math.max(0, y))];
        if (ocr && next.length === 8) closePolygon(next); else setPoly(next); // a text has four corners
      }
      return;
    }
    if (sel >= 0 && boxVisible(shownAnns[sel])) {
      const a = shownAnns[sel], g = a.geometry;
      if (a.shape_type === "polygon") {
        const vi = g.findIndex((_, i) => i % 2 === 0 && near(g[i], g[i + 1]));
        if (vi >= 0 && e.altKey) { patchShown(sel, { geometry: removeVertex(g, vi / 2) }); return; }
        if (vi >= 0) { setDrag({ kind: "vertex", index: sel, vi: vi / 2, geom: g, moved: false }); setDraft(g); return; }
        const mi = midpoints(g).findIndex(([mx, my]) => near(mx, my));
        if (mi >= 0) {
          const geom = insertVertex(g, mi, ...midpoints(g)[mi]);
          setDrag({ kind: "vertex", index: sel, vi: mi + 1, geom, moved: false });
          setDraft(geom);
          return;
        }
      } else if (a.shape_type === "rotated_box") {
        if (near(...turnHandle(g, 24 / view.s))) { setDrag({ kind: "turn", index: sel, geom: g }); setDraft(g); return; }
        const h = HANDLES.find((hd) => near(...rotatedHandle(g, hd)));
        if (h) { setDrag({ kind: "side", index: sel, handle: h, geom: g }); setDraft(g); return; }
      } else {
        const b = g as Box;
        const h = HANDLES.find((hd) => near(...handlePoint(b, hd)));
        if (h) { setDrag({ kind: "resize", index: sel, handle: h, box: b }); setDraft(b); return; }
      }
    }
    if (tool === "smart") { setDrag({ kind: "ask", x, y }); setDraft(null); return; }
    const hit = e.shiftKey ? -1 : hitTest(shownAnns, x, y, boxVisible);
    if (hit >= 0) {
      setSel(hit);
      const a = shownAnns[hit];
      setDrag({ kind: "move", index: hit, x, y, geom: a.geometry, shape: a.shape_type, moved: false });
      return;
    }
    setSel(-1);
    if (tool === "polygon") {
      if (current != null) setPoly([Math.min(W, Math.max(0, x)), Math.min(H, Math.max(0, y))]);
      return;
    }
    setDrag({ kind: "draw", x, y });
    setDraft(null);
  };
  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    const [x, y] = toImage(e);
    setHover([x, y]);
    if (!drag) return;
    if (drag.kind === "pan") setView((v) => ({ ...v, ox: drag.ox + e.clientX - drag.cx, oy: drag.oy + e.clientY - drag.cy }));
    else if (drag.kind === "ask") { if (Math.hypot(x - drag.x, y - drag.y) * view.s > 6 || draft) setDraft(fromCorners(drag.x, drag.y, x, y, W, H)); }
    else if (drag.kind === "side") setDraft(resizeRotated(drag.geom, drag.handle, x, y));
    else if (drag.kind === "turn") setDraft(turnTo(drag.geom, x, y, e.shiftKey));
    else if (drag.kind === "draw") setDraft(fromCorners(drag.x, drag.y, x, y, W, H));
    else if (drag.kind === "move") {
      if (Math.abs(x - drag.x) * view.s > 2 || Math.abs(y - drag.y) * view.s > 2 || drag.moved) {
        if (!drag.moved) setDrag({ ...drag, moved: true });
        setDraft(drag.shape === "polygon" ? movePolygon(drag.geom, x - drag.x, y - drag.y, W, H) : drag.shape === "rotated_box" ? moveRotated(drag.geom, x - drag.x, y - drag.y, W, H) : moveBox(drag.geom as Box, x - drag.x, y - drag.y, W, H));
      }
    } else if (drag.kind === "resize") setDraft(resizeBox(drag.box, drag.handle, x, y, W, H));
    else if (drag.kind === "vertex") {
      if (!drag.moved) setDrag({ ...drag, moved: true });
      setDraft(setVertex(drag.geom, drag.vi, x, y, W, H));
    }
  };
  /** Add a drawn shape: on a video it starts a track at this frame. */
  function addShape(a: Ann) {
    if (video) {
      const tid = nextTrackId(anns);
      update((v) => [...v, { ...a, track_id: tid, frame }]);
      setSelKey(`t:${tid}`);
      return `t:${tid}`;
    }
    const before = anomaly ? withDefect(anns) : anns; // an image with a defect is not a normal one
    update(() => [...before, a]);
    setSelKey(`i:${before.length}`);
    return `i:${before.length}`;
  }
  /** Ask Segment Anything for the object at the clicks: a new shape, or another outline for the shape ``key``. */
  function ask(clicks: Prompt["clicks"], box: number[] | null, last: Prompt | null) {
    if (current == null || !item) return;
    const n = ++asked.current;
    if (last?.busy) dropped.current = n - 1; // this question takes the place of the one before
    const q: Prompt = { clicks, box, key: last?.key ?? null, busy: true };
    setPrompt(q);
    setMessage("");
    ann.assistShape(item.id, clicks, box, smartAs, frame).then(
      (geometry) => { if (n > dropped.current) smartRef.current(geometry, q, asked.current === n); },
      (e) => { if (n > dropped.current) { if (asked.current === n) setPrompt(null); setMessage((e as Error).message); } });
  }
  /** The shape that another click corrects: the last one, while it is selected or still being looked for. */
  const refining = prompt && (prompt.key ? prompt.key === selKey : prompt.busy) ? prompt : null;
  // called when the answer is there, with the annotations as they are then
  const smartRef = useRef<(geometry: number[] | null, q: Prompt, last: boolean) => void>(() => {});
  smartRef.current = (geometry, { clicks, box, key }, last) => {
    if (!geometry) { if (last) setPrompt(null); setMessage(t("annotate.smart_nothing")); return; }
    const at = key ? shown.findIndex((x) => x.key === key) : -1;
    let made = key;
    if (at >= 0 && key) { patchShown(at, { geometry: geometry.map((v) => Math.round(v * 10) / 10) }); setSelKey(key); }
    else if (current != null) made = addShape({ ...newShape(smartAs, geometry, current), source: "sam" });
    if (last) setPrompt({ clicks, box, key: made, busy: false }); // else the next object is being looked for already
  };
  function closePolygon(points: number[]) {
    if (points.length >= 6 && polygonArea(points) > 1 && current != null) addShape(newPolygon(points, current));
    setPoly(null);
  }
  const shiftRef = useRef(false); // whether the click that asks the smart tool adds to the last object
  const onUp = (e: RPointerEvent<SVGSVGElement>) => {
    shiftRef.current = e.shiftKey;
    if (drag?.kind === "ask") {
      if (draft && draft[2] >= MIN_BOX && draft[3] >= MIN_BOX) ask([], [draft[0], draft[1], draft[0] + draft[2], draft[1] + draft[3]], null);
      else if (refining && shiftRef.current) ask([...refining.clicks, [drag.x, drag.y, 1]], refining.box, refining);
      else ask([[drag.x, drag.y, 1]], null, null);
    } else if (drag && draft) {
      const round = () => draft.map((n) => Math.round(n * 10) / 10);
      const okBox = draft[2] >= MIN_BOX && draft[3] >= MIN_BOX;
      if (drag.kind === "draw" && okBox && current != null) {
        addShape(tool === "rotated" ? newShape("rotated_box", [draft[0] + draft[2] / 2, draft[1] + draft[3] / 2, draft[2], draft[3], 0], current) : newBox(draft as Box, current));
      } else if (drag.kind === "side" || drag.kind === "turn") patchShown(drag.index, { geometry: round() });
      else if (drag.kind === "move" && drag.moved && (drag.shape !== "bbox" || okBox)) patchShown(drag.index, { geometry: round() });
      else if (drag.kind === "resize" && okBox) patchShown(drag.index, { geometry: round() });
      else if (drag.kind === "vertex" && (drag.moved || draft.length !== shownAnns[drag.index]?.geometry.length) && polygonArea(draft) > 0) {
        patchShown(drag.index, { geometry: round() });
      }
    }
    setDrag(null);
    setDraft(null);
  };

  // ------------------------------------------------------------------ actions
  const trackOf = (i: number) => (video ? shown[i]?.ann.track_id ?? null : null);
  /** Change a shown shape: a video track gets a keyframe on this frame, anything else is edited in place. */
  function patchShown(i: number, patch: Partial<Ann>) {
    const x = shown[i];
    if (!x) return;
    const tid = trackOf(i);
    if (tid != null) update((a) => setKey(a, tid, frame, patch, x.ann));
    else update((a) => a.map((v, j) => (j === x.index ? { ...v, ...patch } : v)));
  }
  const setLabel = (labelId: number) => {
    if (sel >= 0 && isShape(shown[sel].ann)) {
      const tid = trackOf(sel), index = shown[sel].index;
      if (tid != null) update((a) => relabelTrack(a, tid, labelId));
      else update((a) => a.map((v, i) => (i === index ? { ...v, label_id: labelId } : v)));
    }
    setCurrent(labelId);
  };
  const remove = (i: number) => {
    const tid = trackOf(i), index = shown[i]?.index ?? -1;
    if (tid != null) update((a) => removeTrack(a, tid));
    else if (index >= 0) update((a) => a.filter((_, j) => j !== index));
    setSelKey(null);
    forget(); // shapes are numbered anew
  };
  /** The text a person typed or confirmed for a box; it is not a prediction any more. The box is looked up as it was then: the
   * field can report a moment after another one was selected. */
  const typed = (box: Ann, text: string) => update((a) => (!a.includes(box) ? a : a.map((v) => (v === box ? { ...v, status: "accepted", attributes: { ...v.attributes, text } } : v))));
  /** Say no to a prediction: the shape goes, or only the text that a model read in a box somebody drew. */
  const reject = (i: number) => {
    const x = shown[i], back = x && trackOf(i) == null ? rejected(x.ann) : null;
    if (back) update((a) => a.map((v, j) => (j === x.index ? back : v))); else remove(i);
  };
  const settle = (a: Ann[]) => (anomaly && a.some((v) => v.status === "accepted" && !(v.shape_type === "tag" && v.label_id === GOOD_TAG)) ? withDefect(a) : a);
  const acceptAt = (i?: number) => {
    if (i === undefined) update((a) => settle(accept(a)));
    else if (trackOf(i) != null) { const tid = trackOf(i); update((a) => a.map((v) => (v.track_id === tid && v.status === "pending" ? { ...v, status: "accepted", flag: "" } : v))); }
    else if (shown[i]?.index >= 0) update((a) => settle(accept(a, shown[i].index)));
  };
  /** Apply a whole-track edit; a merge that would put two boxes on one frame is refused with a message. */
  const trackEdit = (fn: (a: Ann[]) => Ann[], keepSelection = true) => {
    let next: Ann[];
    try { next = fn(anns); } catch (e) {
      if (e instanceof TrackConflict) { setMessage(t("annotate.track_conflict", { count: e.frames.length, frame: e.frames[0] + 1 })); return false; }
      throw e;
    }
    setMessage("");
    update(() => next);
    if (!keepSelection) setSelKey(null);
    return true;
  };
  const rejectPending = () => { update(rejectAll); setSelKey(null); };
  const setAttr = (name: string, value: unknown) => {
    if (sel >= 0) patchShown(sel, { attributes: { ...shown[sel].ann.attributes, [name]: value } });
  };

  // ------------------------------------------------------------------ video
  const seek = useCallback((f: number) => setFrame(Math.max(0, Math.min(Math.max(frames - 1, 0), Math.round(f)))), [frames]);
  const selTrack = sel >= 0 ? trackOf(sel) : (selKey?.startsWith("t:") ? Number(selKey.slice(2)) : null);
  const jumpKey = (dir: 1 | -1) => {
    const ks = keyFrames(anns, selTrack);
    const f = dir > 0 ? ks.find((k) => k > frame) : [...ks].reverse().find((k) => k < frame);
    if (f !== undefined) seek(f);
  };
  const chosenCut = cut != null ? cutsOf(anns).find((c) => c.geometry[0] === cut) : undefined;
  /** I and O: the start and end of the chosen stretch, or of a new one. */
  const markAt = (side: 0 | 1) => {
    setMessage("");
    if (chosenCut && (side || frame <= chosenCut.geometry[1])) {
      const k = cutsOf(anns).indexOf(chosenCut), next = moveCut(anns, chosenCut.geometry[0], side, frame);
      update(() => next);
      setCut(cutsOf(next)[k].geometry[0]);
    } else if (!side) { setCut(null); setMark({ first: frame, last: null }); } // past its end: a new one begins
    else if (mark) { setMark({ ...mark, last: frame }); setPlaying(false); }
  };
  /** A class was picked: for the chosen or marked stretch, else for the whole video. */
  const pickClass = (labelId: number) => {
    setMessage("");
    if (chosenCut) update((a) => labelCut(a, chosenCut.geometry[0], labelId));
    else if (mark) {
      const res = addCut(anns, mark.first, mark.last ?? frame, labelId);
      if ("inTheWay" in res) { const [a, b] = res.inTheWay.geometry; setMessage(t("cuts.in_the_way", { from: a + 1, to: b + 1 })); return; }
      update(() => res.anns);
      setMark(null);
    } else if (anns.some(isCut)) setMessage(t("cuts.first_mark"));
    else update((a) => chooseClass(a, labelId));
  };
  const dropCut = (start: number) => { update((a) => removeCut(a, start)); setCut(null); };
  const endSelected = () => { if (sel >= 0 && trackOf(sel) != null) { const x = shown[sel]; update((a) => endTrack(a, x.ann.track_id!, frame, x.ann)); setSelKey(null); } };
  const frameUrl = useCallback((f: number) => ann.frameUrl(id, f), [id]);
  const loaded = useLoadedImage(video ? frameUrl(frame) : "");
  useEffect(() => {
    if (!video || !playing) return;
    if (loaded !== frameUrl(frame)) return; // wait until the frame is on screen
    if (frame >= frames - 1) { setPlaying(false); return; }
    const h = window.setTimeout(() => setFrame((f) => Math.min(f + 1, frames - 1)), 1000 / (item?.fps || 25));
    return () => window.clearTimeout(h);
  }, [video, playing, loaded, frame, frames, frameUrl, item?.fps]);
  useEffect(() => { // fetch the next frames ahead (the frame endpoint is cacheable)
    if (!video) return;
    for (let k = 1; k <= (playing ? 8 : 2); k++) if (frame + k < frames) new Image().src = frameUrl(frame + k);
  }, [video, frame, playing, frames, frameUrl]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (asking || inConflict()) return; // the question has the keys
      const k = e.key;
      if (typesText(e.target)) return;
      if ((e.target as HTMLInputElement).type === "range" && /^(Arrow|Page|Home|End)/.test(k)) return; // the slider moves itself
      const mod = e.ctrlKey || e.metaKey;
      if (k === " ") { if (!space.current) spaceUsed.current = false; space.current = true; e.preventDefault(); return; }
      if (mod && k.toLowerCase() === "z") { e.preventDefault(); history(e.shiftKey ? redo : undo); return; }
      if (mod && k.toLowerCase() === "y") { e.preventDefault(); history(redo); return; }
      if (mod && k.toLowerCase() === "s") { e.preventDefault(); void flush(); return; }
      if (mod) return;
      if (classify) { // classification project: one class per image, no drawing
        const pend = imageClass(anns, tags).pending;
        const guess = anns.some((a) => isCut(a) && a.status === "pending");
        if (/^[1-9]$/.test(k) && tags[Number(k) - 1]) pickClass(tags[Number(k) - 1].id);
        else if (video && (k === "i" || k === "I")) markAt(0);
        else if (video && (k === "o" || k === "O")) markAt(1);
        else if (video && k === "Escape") { setCut(null); setMark(null); }
        else if (chosenCut && (k === "Delete" || k === "Backspace")) { e.preventDefault(); dropCut(chosenCut.geometry[0]); }
        else if ((k === "a" || k === "A") && guess) update((a) => (chosenCut ? labelCut(a, chosenCut.geometry[0], chosenCut.label_id) : acceptCuts(a)));
        else if ((k === "x" || k === "X") && guess) { if (chosenCut?.status === "pending") dropCut(chosenCut.geometry[0]); else if (!chosenCut) update(rejectCuts); }
        else if (video && (k === "[" || k === "]")) { const f = nextEdge(anns, frame, k === "]" ? 1 : -1); if (f != null) { setPlaying(false); seek(f); } }
        else if (video && e.shiftKey && (k === "ArrowLeft" || k === "ArrowRight")) { e.preventDefault(); setPlaying(false); seek(frame + (k === "ArrowLeft" ? -1 : 1) * Math.round(item?.fps || 25)); }
        else if ((k === "a" || k === "A") && pend.length) update((a) => chooseClass(a, pend[0].label_id));
        else if ((k === "x" || k === "X") && pend.length) update(rejectPendingClass);
        else if (k === "h" || k === "H") setShowPending((v) => !v);
        else if (k === "f" || k === "F") fit();
        else if (video && (k === "," || k === ".")) { setPlaying(false); seek(frame + (k === "," ? -1 : 1)); }
        else if (k === "ArrowRight" || k === "PageDown") void go(next);
        else if (k === "ArrowLeft" || k === "PageUp") void go(prev);
        else if (k === "Enter" && canFinish(anns, tags)) { e.preventDefault(); finish(e.shiftKey ? "reviewed" : "done"); } // like the button
        return;
      }
      if (poly) { // placing polygon points
        if (k === "Enter") { e.preventDefault(); closePolygon(poly); return; }
        if (k === "Escape") { setPoly(null); return; }
        if (k === "Backspace" || k === "Delete") { e.preventDefault(); setPoly(poly.length > 2 ? poly.slice(0, -2) : null); return; }
      }
      const byKey = tools.find((v) => TOOL_KEYS[v] === k.toUpperCase());
      if (byKey) { setTool(byKey); return; }
      if (anomaly && (k === "n" || k === "N")) { update(markGood); setSelKey(null); return; }
      if (sel >= 0 && shown[sel].ann.shape_type === "rotated_box" && "[]{}".includes(k)) {
        const g = shown[sel].ann.geometry;
        patchShown(sel, { geometry: [...g.slice(0, 4), normAngle(g[4] + { "[": -1, "]": 1, "{": -15, "}": 15 }[k as "["])] });
        return;
      }
      if (ocr && k === "Enter" && sel >= 0) { e.preventDefault(); textRef.current?.focus(); return; }
      if (tool === "smart" && refining && k === "Backspace" && refining.clicks.length > (refining.box ? 0 : 1)) { e.preventDefault(); ask(refining.clicks.slice(0, -1), refining.box, refining); return; }
      if (video && (k === "," || k === "." || k === "ArrowLeft" || k === "ArrowRight")) {
        e.preventDefault();
        setPlaying(false);
        seek(frame + (k === "," || k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1));
        return;
      }
      if (video && (k === "[" || k === "]")) { setPlaying(false); jumpKey(k === "]" ? 1 : -1); return; }
      if (video && (k === "p" || k === "P")) { setPlaying((v) => !v); return; }
      if (video && (k === "o" || k === "O")) { endSelected(); return; }
      if (video && (k === "e" || k === "E")) { const f = nextFlag(anns, frame); if (f != null) { setPlaying(false); seek(f); } return; }
      if (video && (k === "Home" || k === "End")) { e.preventDefault(); seek(k === "Home" ? 0 : frames - 1); return; }
      if (/^[1-9]$/.test(k) && labels[Number(k) - 1]) setLabel(labels[Number(k) - 1].id);
      else if ((k === "Delete" || k === "Backspace") && sel >= 0) remove(sel);
      else if (k === "Escape") { setSel(-1); setDrag(null); setDraft(null); setPoly(null); forget(); }
      else if (k === "a" || k === "A") acceptAt(e.shiftKey || sel < 0 ? undefined : sel);
      else if (k === "x" || k === "X") { if (sel >= 0 && shown[sel].ann.status === "pending") reject(sel); else if (e.shiftKey) rejectPending(); }
      else if (k === "h" || k === "H") setShowPending((v) => !v);
      else if (k === "f" || k === "F") fit();
      else if (k === "Tab") {
        e.preventDefault();
        const vis = shownAnns.map((a, i) => [a, i] as const).filter(([a]) => boxVisible(a)).map(([, i]) => i);
        if (vis.length) { const p = vis.indexOf(sel); setSel(vis[(p + (e.shiftKey ? vis.length - 1 : 1)) % vis.length]); }
      } else if (k === "ArrowRight" || k === "PageDown") void go(next);
      else if (k === "ArrowLeft" || k === "PageUp") void go(prev);
      else if (k === "Enter") { e.preventDefault(); finish(e.shiftKey ? "reviewed" : "done"); } // else this key also presses the button of the question
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key !== " " || !space.current) return;
      space.current = false;
      if (video && !spaceUsed.current && !asking && !inConflict()) setPlaying((v) => !v); // held with the mouse it moves the view
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKeyUp);
    return () => { window.removeEventListener("keydown", onKey); window.removeEventListener("keyup", onKeyUp); };
  });

  const g = t("annotate.title");
  const commands: PaletteItem[] = [
    { id: "an:done", group: g, label: t("annotate.mark_done"), hint: "Enter", run: () => finish("done") },
    { id: "an:reviewed", group: g, label: t("annotate.mark_reviewed"), hint: "Shift Enter", run: () => finish("reviewed") },
    { id: "an:accept", group: g, label: t("annotate.accept_all"), hint: "Shift A", run: () => acceptAt() },
    { id: "an:reject", group: g, label: t("annotate.reject_all"), hint: "Shift X", run: rejectPending },
    { id: "an:clear", group: g, label: t("annotate.clear"), run: () => update(() => []) },
    { id: "an:pending", group: g, label: t("annotate.toggle_pending"), hint: "H", run: () => setShowPending((v) => !v) },
    { id: "an:back", group: g, label: t("annotate.back"), run: () => void flush().then(() => navigate(`/data/${dsId}`)) },
  ];
  usePageCommands("annotate", commands);

  if (data.error) return <div className="p-6"><ErrorBox error={data.error} onRetry={() => data.refetch()} /></div>;
  if (!item || !ds.data) return <div className="p-6"><Loading /></div>;

  const selected = sel >= 0 ? shown[sel].ann : undefined;
  const selLabel = selected ? labelById.get(selected.label_id) : undefined;
  const boxes = shownAnns.map((a, i) => [a, i] as const).filter(([a]) => isShape(a));
  const objectCount = video ? byTrack.size : boxes.length;
  const pendingCount = anns.filter((a) => a.status === "pending").length;
  const tagIds = new Set(anns.filter((a) => a.shape_type === "tag").map((a) => a.label_id));
  const stroke = 2 / view.s;

  return (
    <div className="flex h-full flex-col">
      <Modal open={asking != null} onOpenChange={(o) => { if (!o) setAsking(null); }} title={t(video ? "annotate.ask_title_video" : "annotate.ask_title")}>
        <p className="mt-0 text-sm">{classify ? t("cuts.ask", { n: waiting }) : t("annotate.ask_text", { count: waiting })}</p>
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="ghost" onClick={() => setAsking(null)}>{t("common.cancel")}</Button>
          <Button onClick={() => finishWith(rejectPending)}>{t("annotate.ask_reject")}</Button>
          <Button variant="primary" autoFocus onClick={() => finishWith(() => acceptAt())}>{t("annotate.ask_accept")}</Button>
        </div>
      </Modal>
      {/* top bar */}
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={`/data/${item.dataset_id}`} onClick={() => void flush()} className="shrink-0 text-sm no-underline">← {ds.data.name}</Link>
        <span className="min-w-0 truncate text-sm" title={item.path}>{item.name}</span>
        <Tag tone={STATUS_TONE[item.status]}>{item.status === "done" && !item.n_ann && !anomaly && !classify ? t("data.negative") : t(`data.s_${item.status}`)}</Tag>
        <ItemPeople item={item} />
        <span className={clsx("text-xs", save === "error" ? "text-red" : "text-muted")} role="status">{t(`annotate.${save}`)}</span>
        <div className="flex-1" />
        {!classify && <div role="group" aria-label={t("annotate.tool")} className="flex overflow-hidden rounded-lg border border-line2">
          {tools.map((v) => (
            <button key={v} type="button" onClick={() => setTool(v)} aria-pressed={tool === v} title={TOOL_KEYS[v]}
              className={clsx("h-9 px-3 text-sm", tool === v ? "bg-accent-soft text-accent" : "text-muted hover:bg-hover hover:text-text")}>
              {t(`annotate.tool_${v}`)}
            </button>
          ))}
        </div>}
        {tool === "smart" && smartShapes.length > 1 && (
          <select value={smartAs} onChange={(e) => { setSmartShape(e.target.value as AssistShape); localStorage.setItem(SMART_KEY, e.target.value); }} aria-label={t("annotate.smart_makes")} title={t("annotate.smart_makes")} className={compactCls}>
            {smartShapes.map((v) => <option key={v} value={v}>{t(`annotate.smart_${v}`)}</option>)}
          </select>
        )}
        <button type="button" onClick={() => history(undo)} disabled={!hist.past.length} title="Ctrl Z" className={clsx(compactCls, "disabled:opacity-40")}>{t("annotate.undo")}</button>
        <button type="button" onClick={() => history(redo)} disabled={!hist.future.length} title="Ctrl Shift Z" className={clsx(compactCls, "disabled:opacity-40")}>{t("annotate.redo")}</button>
        <button type="button" onClick={fit} title="F" className={compactCls}>{t("annotate.fit")}</button>
        <button type="button" onClick={() => void go(prev)} disabled={!prev} title="←" aria-label={t("annotate.prev")} className={clsx(compactCls, "w-9 disabled:opacity-40")}>‹</button>
        <button type="button" onClick={() => void go(next)} disabled={!next} title="→" aria-label={t("annotate.next")} className={clsx(compactCls, "w-9 disabled:opacity-40")}>›</button>
        {!classify && <button type="button" onClick={() => finish("done")} title="Enter" className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">
          {objectCount || anomaly ? t("annotate.done_next") : t("annotate.negative_next")}
        </button>}
      </header>
      {message && <div role="status" className="bg-gold-soft px-4 py-1.5 text-sm text-gold">{message}</div>}

      <div className="flex min-h-0 flex-1">
        {/* thumbnails */}
        {strip && <Strip datasetId={item.dataset_id} walk={walk} current={item.id} onPick={(i) => void go(i)} />}
        <button type="button" onClick={() => setStrip((v) => !v)} aria-label={t("annotate.toggle_strip")} className="w-3 shrink-0 border-r border-line text-[10px] text-muted hover:bg-hover">{strip ? "‹" : "›"}</button>

        {/* canvas */}
        <div className="flex min-w-0 flex-1 flex-col">
        <div ref={wrapRef} className="relative min-h-0 flex-1 overflow-hidden bg-inner" onWheel={onWheel} onContextMenu={(e) => e.preventDefault()}>
          <svg
            className={clsx("absolute inset-0 h-full w-full touch-none select-none", drag?.kind === "pan" ? "cursor-grabbing" : "cursor-crosshair")}
            onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={() => setHover(null)}
            role="application" aria-label={t("annotate.canvas")}
          >
            <g transform={`translate(${view.ox} ${view.oy}) scale(${view.s})`}>
              <image href={video ? loaded || frameUrl(frame) : ann.imageUrl(item.id)} width={W} height={H} preserveAspectRatio="none" pointerEvents="none" />
              {video && trackView.trails && boxes.map(([a]) => {
                if (!boxVisible(a) || a.track_id == null) return null;
                const pts = trackTrail(anns, a.track_id, frame, trackView.trail, byTrack);
                if (pts.length < 2) return null;
                const color = trackView.byTrack ? trackColor(a.track_id) : labelById.get(a.label_id)?.color ?? "#999";
                return <polyline key={`trail${a.track_id}`} data-testid={`trail-${a.track_id}`} points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke={color}
                  strokeWidth={stroke * 0.75} strokeOpacity={0.8} strokeLinejoin="round" strokeLinecap="round" pointerEvents="none" />;
              })}
              {boxes.map(([a, i]) => {
                if (!boxVisible(a)) return null;
                const g = drag && "index" in drag && drag.index === i && draft ? draft : a.geometry;
                const turned = a.shape_type === "rotated_box", isPoly = turned || a.shape_type === "polygon";
                const outline = turned ? rotatedCorners(g) : g;
                const [bx, by] = isPoly ? shapeBox({ shape_type: "polygon", geometry: outline }) : g;
                const lb = labelById.get(a.label_id);
                const color = a.flag ? "var(--red)" : video && trackView.byTrack && a.track_id != null ? trackColor(a.track_id) : lb?.color ?? "#999";
                const pending = a.status === "pending";
                const interp = a.source === "interpolated";
                return (
                  <g key={i}>
                    {(() => {
                      const look = { fill: color, fillOpacity: i === sel ? 0.18 : isPoly ? 0.12 : 0.06, stroke: color, strokeWidth: (i === sel ? 1.25 : 0.75) * stroke,
                        strokeDasharray: pending ? `${6 / view.s} ${4 / view.s}` : interp ? `${2 / view.s} ${3 / view.s}` : undefined, strokeLinejoin: "round" as const };
                      return isPoly ? <polygon points={outline.join(" ")} data-testid={turned ? "rotated-box" : undefined} {...look} /> : <rect x={g[0]} y={g[1]} width={g[2]} height={g[3]} {...look} />;
                    })()}
                    {(turned || (ocr && a.shape_type === "polygon")) && <line x1={outline[0]} y1={outline[1]} x2={outline[2]} y2={outline[3]} stroke={color} strokeWidth={2.5 * stroke} pointerEvents="none" />}
                    <text x={bx} y={by - 4 / view.s} fill={color} fontSize={12 / view.s} fontWeight={600} paintOrder="stroke" stroke="rgba(0,0,0,.7)" strokeWidth={3 / view.s}>
                      {ocr ? String(a.attributes.text || "") || t("annotate.no_text") : lb?.name ?? a.label_id}{a.track_id != null && video && trackView.ids ? ` #${a.track_id}` : ""}{pending && a.confidence != null ? ` ${(a.confidence * 100).toFixed(0)}%` : ""}{a.flag ? ` · ${a.flag.toUpperCase()}` : ""}
                    </text>
                  </g>
                );
              })}
              {selected && boxVisible(selected) && selected.shape_type === "bbox" && !(drag && drag.kind !== "pan" && drag.kind !== "draw" && draft) && HANDLES.map((hd) => {
                const [hx, hy] = handlePoint(selected.geometry as Box, hd);
                return <rect key={hd} x={hx - handleSize / 2} y={hy - handleSize / 2} width={handleSize} height={handleSize} fill="#fff" stroke="#000" strokeWidth={stroke / 2} />;
              })}
              {selected && boxVisible(selected) && selected.shape_type === "rotated_box" && (() => {
                const g = drag && "index" in drag && drag.index === sel && draft ? draft : selected.geometry;
                const [ux, uy] = rotatedHandle(g, "n"), [hx, hy] = turnHandle(g, 24 / view.s);
                return (
                  <g pointerEvents="none">
                    <line x1={ux} y1={uy} x2={hx} y2={hy} stroke="#fff" strokeWidth={stroke / 2} />
                    <circle cx={hx} cy={hy} r={handleSize / 1.7} fill="var(--accent)" stroke="#000" strokeWidth={stroke / 2} data-testid="turn-handle" />
                    {!drag && HANDLES.map((hd) => { const [x, y] = rotatedHandle(g, hd); return <rect key={hd} x={x - handleSize / 2} y={y - handleSize / 2} width={handleSize} height={handleSize} fill="#fff" stroke="#000" strokeWidth={stroke / 2} transform={`rotate(${g[4]} ${x} ${y})`} />; })}
                  </g>
                );
              })()}
              {selected && boxVisible(selected) && selected.shape_type === "polygon" && (() => {
                const g = drag && "index" in drag && drag.index === sel && draft ? draft : selected.geometry;
                return (
                  <g pointerEvents="none">
                    {!drag && midpoints(g).map(([mx, my], k) => <circle key={`m${k}`} cx={mx} cy={my} r={handleSize / 2.6} fill="#fff" fillOpacity={0.55} stroke="#000" strokeWidth={stroke / 3} />)}
                    {g.map((_, k) => (k % 2 ? null : <circle key={k} cx={g[k]} cy={g[k + 1]} r={handleSize / 2} fill="#fff" stroke="#000" strokeWidth={stroke / 2} />))}
                  </g>
                );
              })()}
              {poly && (() => {
                const color = labelById.get(current ?? -1)?.color ?? "#fff";
                const pts = hover ? [...poly, ...hover] : poly;
                const closing = hover && poly.length >= 6 && Math.abs(hover[0] - poly[0]) <= handleSize && Math.abs(hover[1] - poly[1]) <= handleSize;
                return (
                  <g pointerEvents="none">
                    <polygon points={pts.join(" ")} fill={color} fillOpacity={0.1} stroke="none" />
                    <polyline points={pts.join(" ")} fill="none" stroke={color} strokeWidth={stroke} strokeLinejoin="round" />
                    {poly.map((_, k) => (k % 2 ? null : <circle key={k} cx={poly[k]} cy={poly[k + 1]} r={(k === 0 ? (closing ? 1 : 0.7) : 0.45) * handleSize} fill={k === 0 ? color : "#fff"} stroke="#000" strokeWidth={stroke / 2} />))}
                  </g>
                );
              })()}
              {prompt && tool === "smart" && (
                <g pointerEvents="none">
                  {prompt.clicks.map(([x, y, inside], k) => <circle key={k} cx={x} cy={y} r={5 / view.s} fill={inside ? "#2ecc71" : "#ff5b5b"} stroke="#fff" strokeWidth={1.5 / view.s} data-testid="smart-click" />)}
                </g>
              )}
              {(drag?.kind === "draw" || drag?.kind === "ask") && draft && (
                <rect x={draft[0]} y={draft[1]} width={draft[2]} height={draft[3]} fill="none" stroke={labelById.get(current ?? -1)?.color ?? "#fff"} strokeWidth={stroke} />
              )}
              {hover && !drag && (
                <g stroke="rgba(255,255,255,.35)" strokeWidth={1 / view.s} pointerEvents="none">
                  <line x1={0} x2={W} y1={hover[1]} y2={hover[1]} />
                  <line y1={0} y2={H} x1={hover[0]} x2={hover[0]} />
                </g>
              )}
            </g>
          </svg>
          <div className="pointer-events-none absolute bottom-2 left-2 rounded bg-black/60 px-2 py-0.5 text-[11px] text-white">
            {W}×{H} · {Math.round(view.s * 100)}%{hover ? ` · ${Math.round(hover[0])}, ${Math.round(hover[1])}` : ""}
          </div>
          {prompt?.busy && <div role="status" className="pointer-events-none absolute top-2 left-1/2 -translate-x-1/2 rounded bg-black/70 px-3 py-1 text-xs text-white">{t("mask.smart_busy")}</div>}
          {poly && <div role="status" className="pointer-events-none absolute top-2 left-1/2 -translate-x-1/2 rounded bg-black/70 px-3 py-1 text-xs text-white">{t("annotate.polygon_drawing", { count: poly.length / 2 })}</div>}
        </div>
        {video && (
          <Timeline frames={frames} fps={item.fps} frame={frame} playing={playing} anns={anns} track={selTrack}
            onSeek={(f) => { setPlaying(false); seek(f); }} onPlay={() => setPlaying((v) => !v)} onKey={(d) => { setPlaying(false); if (classify) { const f = nextEdge(anns, frame, d); if (f != null) seek(f); } else jumpKey(d); }}
            onFlag={() => { const f = nextFlag(anns, frame); if (f != null) { setPlaying(false); seek(f); } }}
            lane={classify ? <CutsLane anns={showPending ? anns : rejectCuts(anns)} classes={tags} frames={frames} frame={frame} mark={mark} selected={chosenCut ? cut : null}
              onSelect={(c) => { setCut(c); setMessage(""); if (c != null) setMark(null); }} onSeek={(f) => { setPlaying(false); seek(f); }} onEdit={update} /> : undefined} />
        )}
        </div>

        {/* side panel */}
        <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel">
          {classify && <ClassPanel classes={tags} anns={anns} showPending={showPending} datasetId={item.dataset_id} task={task} onEdit={update} onPick={pickClass} picked={chosenCut?.label_id} onDone={() => finish("done")} />}
          {classify && video && <CutsPanel anns={showPending ? anns : rejectCuts(anns)} classes={tags} fps={item.fps} mark={mark} selected={chosenCut ? cut : null} onMark={markAt}
            onSelect={(c) => { setCut(c); setMessage(""); setMark(null); }} onSeek={(f) => { setPlaying(false); seek(f); }}
            onAccept={(c) => update((a) => labelCut(a, c, a.find((x) => isCut(x) && x.geometry[0] === c)!.label_id))} onRemove={dropCut} />}
          {anomaly && <AnomalyPanel tags={tags} anns={anns} onEdit={(fn) => { update(fn); setSelKey(null); }} />}
          {!classify && (!ocr || labels.length > 1) && <section className="border-b border-line p-3">
            <h2 className="mt-0 mb-2 text-[13px] font-bold text-muted">{t(anomaly ? "annotate.defects" : "annotate.labels")}</h2>
            {!labels.length && <p className="m-0 text-[13px] text-gold">{t("annotate.no_labels")} <Link to={`/data/${item.dataset_id}`}>{t("data.edit_labels")}</Link></p>}
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
              {labels.map((l, i) => (
                <li key={l.id}>
                  <button type="button" onClick={() => setLabel(l.id)} aria-pressed={(selected ? selected.label_id : current) === l.id}
                    className={clsx("flex h-8 w-full items-center gap-2 rounded-md px-2 text-left text-sm", (selected ? selected.label_id : current) === l.id ? "bg-hover text-text" : "text-text hover:bg-hover")}>
                    <span className="num w-4 text-xs text-muted">{i < 9 ? i + 1 : ""}</span>
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: l.color }} />
                    <span className="truncate">{l.name}</span>
                    <span className="num ml-auto text-xs text-muted">{boxes.filter(([a]) => a.label_id === l.id && a.status === "accepted").length || ""}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>}

          {!classify && !anomaly && tags.length > 0 && (
            <section className="border-b border-line p-3">
              <h2 className="mt-0 mb-2 text-[13px] font-bold text-muted">{t("annotate.image_tags")}</h2>
              <div className="flex flex-wrap gap-1.5">
                {tags.map((tg) => (
                  <button key={tg.id} type="button" aria-pressed={tagIds.has(tg.id)} onClick={() => update((a) => toggleTag(a, tg.id))}
                    className={clsx("h-7 rounded-md border px-2 text-xs", tagIds.has(tg.id) ? "border-accent bg-accent-soft text-accent" : "border-line2 text-muted hover:text-text")}>{tg.name}</button>
                ))}
              </div>
            </section>
          )}

          {selected && isShape(selected) && (
            <section className="border-b border-line p-3">
              <h2 className="mt-0 mb-2 text-[13px] font-bold text-muted">{t("annotate.selected")}</h2>
              <div className="mb-2 text-xs text-muted">
                {selected.shape_type === "polygon" ? t("annotate.n_points", { count: selected.geometry.length / 2 }) : selected.shape_type === "rotated_box" ? t("annotate.rotated_size", { w: Math.round(selected.geometry[2]), h: Math.round(selected.geometry[3]), deg: Math.round(selected.geometry[4] * 10) / 10 }) : selected.geometry.map((v) => Math.round(v)).join(", ")} · {t(`annotate.src_${selected.source}`, { defaultValue: selected.source })}
                {selected.confidence != null && ` · ${(selected.confidence * 100).toFixed(0)}%`}
              </div>
              {ocr && !video && <TextField key={selKey} ref={textRef} value={String(selected.attributes.text ?? "")} pending={selected.status === "pending"}
                onChange={(text) => typed(selected, text)}
                onDone={(text) => { // go on with the next box without a text
                  typed(selected, text);
                  const open = boxes.map(([, i]) => i).filter((i) => i !== sel && (!shown[i].ann.attributes.text || shown[i].ann.status === "pending"));
                  if (open.length) setSel(open.find((i) => i > sel) ?? open[0]); else setSelKey(null);
                }} />}
              {selected.status === "pending" && (
                <div className="mb-2 flex gap-2">
                  <button type="button" onClick={() => acceptAt(sel)} className="h-8 flex-1 rounded-md bg-accent text-xs font-bold text-accent-ink">{t("annotate.accept")} (A)</button>
                  <button type="button" onClick={() => reject(sel)} className="h-8 flex-1 rounded-md border border-line2 text-xs">{t("annotate.reject")} (X)</button>
                </div>
              )}
              {video && selected.track_id != null && (
                <div className="mb-2 flex flex-col gap-1.5 text-xs">
                  <span className="text-muted">{t("annotate.track_n", { id: selected.track_id })}</span>
                  <div className="flex flex-wrap gap-1.5">
                    <button type="button" onClick={endSelected} title="O" className={clsx(compactCls, "h-7 text-xs")}>{t("annotate.end_track")} (O)</button>
                    {shown[sel].index >= 0 && keyFrames(anns, selected.track_id).length > 1 && (
                      <button type="button" onClick={() => update((a) => removeKey(a, selected.track_id!, frame))} className={clsx(compactCls, "h-7 text-xs")}>{t("annotate.remove_key")}</button>
                    )}
                  </div>
                  <TrackTools key={selected.track_id} anns={anns} track={selected.track_id} frame={frame} frames={frames} labelById={labelById}
                    onEdit={trackEdit} onSelect={(tid) => setSelKey(`t:${tid}`)} />
                </div>
              )}
              <Attributes label={selLabel} values={selected.attributes} onChange={setAttr} />
              <button type="button" onClick={() => remove(sel)} className="mt-2 text-xs text-red hover:underline">{video && selected.track_id != null ? t("annotate.delete_track") : t("common.delete")} (Del)</button>
            </section>
          )}

          {!classify && <section className="flex-1 shrink-0 p-3">
            <div className="mb-2 flex items-center">
              <h2 className="m-0 text-[13px] font-bold text-muted">{video ? t("annotate.tracks", { count: objectCount }) : t("annotate.objects", { count: boxes.length })}</h2>
              {pendingCount > 0 && <button type="button" onClick={() => acceptAt()} className="ml-auto text-xs text-accent hover:underline">{t("annotate.accept_n", { count: pendingCount })}</button>}
            </div>
            {video ? (
              <>
                <TrackViewOptions value={trackView} onChange={setTrackView} />
                <TrackList anns={anns} frame={frame} frames={frames} labelById={labelById} selected={selTrack}
                  onReview={(tid, ok) => trackEdit((a) => reviewTrack(a, tid, ok))}
                  onPick={(tid, first) => { setSelKey(`t:${tid}`); if (!shown.some((x) => x.key === `t:${tid}`)) { setPlaying(false); seek(first); } }} />
              </>
            ) : (
            <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
              {boxes.map(([a, i]) => {
                const lb = labelById.get(a.label_id);
                return (
                  <li key={i}>
                    <button type="button" onClick={() => setSel(i)} className={clsx("flex h-8 w-full items-center gap-2 rounded-md px-2 text-left text-[13px]", i === sel ? "bg-hover" : "hover:bg-hover", !boxVisible(a) && "opacity-50")}>
                      <span className={clsx("h-2.5 w-2.5 rounded-sm", a.status === "pending" && "border border-dashed")} style={{ background: a.status === "pending" ? "transparent" : lb?.color, borderColor: lb?.color }} />
                      <span className={clsx("truncate", ocr && !a.attributes.text && "text-gold")}>{ocr ? String(a.attributes.text || "") || t("annotate.no_text") : lb?.name ?? a.label_id}</span>
                      {a.flag && <Tag tone="red">{a.flag.toUpperCase()}</Tag>}
                      <span className="num ml-auto text-xs text-muted">{a.confidence != null ? `${(a.confidence * 100).toFixed(0)}%` : ""}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
            )}
            {!objectCount && <p className="m-0 text-[13px] text-muted">{t(video ? "annotate.video_hint" : `annotate.empty_hint${["rotated", "ocr", "anomaly"].includes(task) ? `_${task}` : ""}`)}</p>}
          </section>}
          <details className="border-t border-line p-3 text-xs text-muted">
            <summary className="cursor-pointer">{t("annotate.shortcuts")}</summary>
            <p className="mb-0 whitespace-pre-line leading-5">{t(classify ? "annotate.shortcut_list_class" : "annotate.shortcut_list")}</p>
            {tools.includes("polygon") && <p className="mb-0 whitespace-pre-line leading-5">{t("annotate.polygon_shortcuts")}</p>}
            {tools.includes("rotated") && <p className="mb-0 whitespace-pre-line leading-5">{t("annotate.rotated_shortcuts")}</p>}
            {tools.includes("smart") && <p className="mb-0 whitespace-pre-line leading-5">{t("annotate.smart_shortcuts")}</p>}
            {(ocr || anomaly) && <p className="mb-0 whitespace-pre-line leading-5">{t(`annotate.${task}_shortcuts`)}</p>}
            {video && <p className="mb-0 whitespace-pre-line leading-5">{t(classify ? "annotate.video_shortcuts_class" : "annotate.video_shortcuts")}</p>}
          </details>
        </aside>
      </div>
    </div>
  );
}

/** The text of a box. Typing keeps the box selected; Enter goes on with the next box that has no text. */
function TextField({ value, pending, onChange, onDone, ref }: { value: string; pending: boolean; onChange: (v: string) => void; onDone: (v: string) => void; ref: Ref<HTMLInputElement> }) {
  const { t } = useTranslation();
  const [text, setText] = useState(value);
  const now = useRef({ text, value, onChange });
  now.current = { text, value, onChange };
  useEffect(() => setText(value), [value]);
  const store = () => { const n = now.current, v = n.text.trim(); if (v !== n.value) { n.value = v; n.onChange(v); } };
  useEffect(() => () => store(), []); // eslint-disable-line react-hooks/exhaustive-deps -- a click on the canvas takes the field away before it loses the focus
  return (
    <div className="mb-2">
      <label htmlFor="box-text" className="mb-1 block text-xs text-muted">{t("annotate.text")}</label>
      <input id="box-text" ref={ref} autoFocus={!value || pending} value={text} onChange={(e) => setText(e.target.value)} onBlur={store} autoComplete="off" spellCheck={false}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return; // Enter picks a word of an input method
          if (e.key === "Enter") { e.preventDefault(); now.current.value = text.trim(); onDone(text.trim()); }
          else if (e.key === "Escape") { now.current.text = value; setText(value); e.currentTarget.blur(); }
        }} className={clsx(compactCls, "h-9 w-full")} />
      <p className="mt-1 mb-0 text-[11px] text-muted">{t("annotate.text_hint")}</p>
    </div>
  );
}

/** Anomaly projects: whether the image is normal, or which defects it has without outlining them. */
function AnomalyPanel({ tags, anns, onEdit }: { tags: TagDef[]; anns: Ann[]; onEdit: (fn: (a: Ann[]) => Ann[]) => void }) {
  const { t } = useTranslation();
  const state = (id: number) => anns.find((a) => a.shape_type === "tag" && a.label_id === id)?.status;
  const areas = anns.filter((a) => a.shape_type !== "tag").length;
  const look = (id: number, on: string) => clsx("h-8 rounded-md border px-3 text-[13px]", state(id) === "accepted" ? on : state(id) === "pending" ? "border-dashed border-blue text-blue" : "border-line2 hover:bg-hover");
  return (
    <section className="border-b border-line p-3" data-testid="anomaly-panel">
      <h2 className="mt-0 mb-2 text-[13px] font-bold text-muted">{t("annotate.image_state")}</h2>
      <button type="button" aria-pressed={state(GOOD_TAG) === "accepted"} onClick={() => onEdit(markGood)} className={clsx(look(GOOD_TAG, "border-accent bg-accent-soft text-accent"), "mb-2 w-full")}>{t("annotate.good")}{state(GOOD_TAG) === "pending" ? "?" : ""} (N)</button>
      <div className="flex flex-wrap gap-1.5">
        {tags.filter((x) => x.id !== GOOD_TAG).map((x) => (
          <button key={x.id} type="button" aria-pressed={state(x.id) === "accepted"} className={look(x.id, "border-red bg-red-soft text-red")}
            onClick={() => onEdit((a) => (state(x.id) === "pending" ? withDefect(a).map((v) => (v.shape_type === "tag" && v.label_id === x.id ? { ...v, status: "accepted" } : v)) : toggleTag(withDefect(a), x.id)))}>{x.name}{state(x.id) === "pending" ? "?" : ""}</button>
        ))}
      </div>
      <p className="mt-2 mb-0 text-xs text-muted" data-testid="anomaly-state">{t(areas ? "annotate.state_areas" : state(GOOD_TAG) === "accepted" ? "annotate.state_good" : tags.some((x) => state(x.id) === "accepted") ? "annotate.state_defect" : "annotate.state_open", { count: areas })}</p>
    </section>
  );
}

function Attributes({ label, values, onChange }: { label?: Label; values: Record<string, unknown>; onChange: (name: string, v: unknown) => void }) {
  if (!label?.attributes.length) return null;
  return (
    <div className="flex flex-col gap-1.5">
      {label.attributes.map((a) => (
        <label key={a.name} className="flex items-center gap-2 text-[13px]">
          {a.type === "bool" && <input type="checkbox" checked={Boolean(values[a.name])} onChange={(e) => onChange(a.name, e.target.checked)} />}
          <span className="w-24 truncate">{a.name}</span>
          {a.type === "select" && (
            <select value={String(values[a.name] ?? "")} onChange={(e) => onChange(a.name, e.target.value || undefined)} className={clsx(compactCls, "h-8 flex-1")}>
              <option value="">—</option>
              {(a.options ?? []).map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          )}
          {a.type === "text" && <input value={String(values[a.name] ?? "")} onChange={(e) => onChange(a.name, e.target.value)} className={clsx(compactCls, "h-8 flex-1")} />}
        </label>
      ))}
    </div>
  );
}

/** The URL once the browser has the image, so a new frame replaces the old one without a blank. */
function useLoadedImage(url: string): string {
  const [ready, setReady] = useState("");
  useEffect(() => {
    if (!url) return;
    let live = true;
    const img = new Image();
    img.onload = img.onerror = () => { if (live) setReady(url); };
    img.src = url;
    return () => { live = false; };
  }, [url]);
  return ready;
}

function Timeline({ frames, fps, frame, playing, anns, track, onSeek, onPlay, onKey, onFlag, lane: own }: {
  frames: number; fps: number; frame: number; playing: boolean; anns: Ann[]; track: number | null;
  onSeek: (f: number) => void; onPlay: () => void; onKey: (dir: 1 | -1) => void; onFlag: () => void; lane?: ReactNode;
}) {
  const { t } = useTranslation();
  const last = Math.max(frames - 1, 1);
  const pct = (f: number) => `${(f / last) * 100}%`;
  const lane = track != null ? trackSpans(anns, track, frames) : null;
  const allKeys = useMemo(() => keyFrames(anns), [anns]);
  const flags = useMemo(() => flagFrames(anns), [anns]);
  const btn = clsx(compactCls, "h-8 w-9 px-0");
  return (
    <div className="flex shrink-0 flex-col gap-1.5 border-t border-line bg-panel px-3 py-2" aria-label={t("annotate.timeline")}>
      <div className="flex items-center gap-1.5">
        <button type="button" onClick={() => onKey(-1)} title="[" aria-label={t("annotate.prev_key")} className={btn}>⏮</button>
        <button type="button" onClick={() => onSeek(frame - 1)} title=", / ←" aria-label={t("annotate.prev_frame")} className={btn}>‹</button>
        <button type="button" onClick={onPlay} title="P" aria-label={playing ? t("annotate.pause") : t("annotate.play")} className={clsx(btn, "w-11 border-accent text-accent")}>{playing ? "❚❚" : "▶"}</button>
        <button type="button" onClick={() => onSeek(frame + 1)} title=". / →" aria-label={t("annotate.next_frame")} className={btn}>›</button>
        <button type="button" onClick={() => onKey(1)} title="]" aria-label={t("annotate.next_key")} className={btn}>⏭</button>
        {flags.length > 0 && (
          <button type="button" onClick={onFlag} title="E" aria-label={t("annotate.next_error")} className={clsx(compactCls, "h-8 gap-1 px-2 text-xs text-red")}>
            ⚑ {t("annotate.n_errors", { count: flags.length })}
          </button>
        )}
        <input type="range" min={0} max={last} value={frame} onChange={(e) => onSeek(Number(e.target.value))} aria-label={t("annotate.frame")} className="mx-2 min-w-0 flex-1 accent-[var(--accent)]" />
        <span className="num w-40 shrink-0 text-right text-xs text-muted">{t("annotate.frame")} {frame + 1} / {frames} · {fmtTime(frame, fps)}</span>
      </div>
      {own ?? <div className="relative h-4 cursor-pointer rounded bg-inner" role="presentation"
        onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); onSeek(((e.clientX - r.left) / r.width) * last); }}>
        {lane ? (
          <>
            {lane.spans.map(([a, b]) => <div key={a} className="absolute top-1 h-2 rounded-sm bg-accent/40" style={{ left: pct(a), width: `calc(${pct(Math.min(b, frames) - 1)} - ${pct(a)} + 2px)` }} />)}
            {lane.keys.map((k) => <div key={k} className={clsx("absolute top-0.5 h-3 w-1.5 -translate-x-1/2 rounded-sm", lane.outs.includes(k) ? "bg-red" : "bg-accent")} style={{ left: pct(k) }} title={`${k + 1}`} />)}
          </>
        ) : allKeys.map((k) => <div key={k} className="absolute top-1 h-2 w-px bg-muted" style={{ left: pct(k) }} />)}
        {flags.map((f) => <div key={`f${f}`} className="pointer-events-none absolute -top-1 h-1.5 w-1.5 -translate-x-1/2 rounded-full bg-red" style={{ left: pct(f) }} />)}
        <div className="pointer-events-none absolute -top-0.5 h-5 w-0.5 -translate-x-1/2 bg-text" style={{ left: pct(frame) }} />
      </div>}
    </div>
  );
}

function TrackViewOptions({ value, onChange }: { value: TrackView; onChange: (patch: Partial<TrackView>) => void }) {
  const { t } = useTranslation();
  const box = "flex items-center gap-1 text-xs text-muted";
  return (
    <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1" data-testid="track-view">
      <label className={box}><input type="checkbox" checked={value.ids} onChange={(e) => onChange({ ids: e.target.checked })} />{t("annotate.show_ids")}</label>
      <label className={box}><input type="checkbox" checked={value.byTrack} onChange={(e) => onChange({ byTrack: e.target.checked })} />{t("annotate.color_by_track")}</label>
      <label className={box}><input type="checkbox" checked={value.trails} onChange={(e) => onChange({ trails: e.target.checked })} />{t("annotate.trails")}</label>
      {value.trails && (
        <label className={box}>{t("annotate.trail_length")}
          <input type="number" min={2} max={1000} value={value.trail} onChange={(e) => onChange({ trail: Math.max(2, Math.min(1000, Number(e.target.value) || 2)) })}
            className="h-6 w-16 rounded border border-line2 bg-inner px-1 text-xs text-text" />
        </label>
      )}
    </div>
  );
}

/** Whole-track edits for the selected track: its id, merging, splitting, cutting frames out and swapping ids after an ID switch. */
function TrackTools({ anns, track, frame, frames, labelById, onEdit, onSelect }: {
  anns: Ann[]; track: number; frame: number; frames: number; labelById: Map<number, Label>;
  onEdit: (fn: (a: Ann[]) => Ann[], keepSelection?: boolean) => boolean; onSelect: (track: number) => void;
}) {
  const { t } = useTranslation();
  const [newId, setNewId] = useState(String(track));
  const [from, setFrom] = useState(frame + 1);
  const [to, setTo] = useState(frame + 1);
  const [other, setOther] = useState<number | "">("");
  const others = [...tracks(anns).keys()].filter((k) => k !== track);
  const input = "h-7 rounded-md border border-line2 bg-inner px-1.5 text-xs text-text";
  const btn = clsx(compactCls, "h-7 shrink-0 whitespace-nowrap text-xs disabled:opacity-40");
  const otherName = (k: number) => {
    const first = anns.find((a) => a.track_id === k && !isOutside(a));
    return `#${k} ${first ? labelById.get(first.label_id)?.name ?? "" : ""}`;
  };
  const last = Math.max(frames, 1);
  const pending = anns.some((a) => a.track_id === track && a.status === "pending");
  return (
    <div className="flex flex-col gap-1.5 border-t border-line pt-2" data-testid="track-tools">
      <div className="flex items-center gap-1.5">
        <label htmlFor="track-id" className="w-20 shrink-0 text-muted">{t("annotate.track_id")}</label>
        <input id="track-id" type="number" min={1} value={newId} onChange={(e) => setNewId(e.target.value)} className={clsx(input, "w-16")} />
        <button type="button" className={btn} disabled={!(Number(newId) >= 1) || Number(newId) === track}
          onClick={() => { const to = Math.round(Number(newId)); if (onEdit((a) => setTrackId(a, track, to))) onSelect(to); }}>{t("editor.apply")}</button>
      </div>
      <p className="m-0 text-[11px] text-muted">{t("annotate.track_id_hint")}</p>
      <div className="flex flex-wrap gap-1.5">
        <button type="button" className={btn} disabled={frame <= 0} title={t("annotate.split_hint")}
          onClick={() => { const nid = nextTrackId(anns); onEdit((a) => splitTrack(a, track, frame, nid)); }}>{t("annotate.split_here")}</button>
        {pending && <button type="button" className={btn} onClick={() => onEdit((a) => reviewTrack(a, track, true))}>{t("annotate.accept_track")}</button>}
        {pending && <button type="button" className={btn} onClick={() => onEdit((a) => reviewTrack(a, track, false), false)}>{t("annotate.reject_track")}</button>}
      </div>
      <div className="flex items-center gap-1.5">
        <span className="w-20 shrink-0 text-muted">{t("annotate.delete_frames")}</span>
        <input type="number" aria-label={t("annotate.from_frame")} min={1} max={last} value={from} onChange={(e) => setFrom(Number(e.target.value))} className={clsx(input, "w-14 min-w-0")} />
        <span className="text-muted">–</span>
        <input type="number" aria-label={t("annotate.to_frame")} min={1} max={last} value={to} onChange={(e) => setTo(Number(e.target.value))} className={clsx(input, "w-14 min-w-0")} />
        <button type="button" className={btn} disabled={!(from >= 1 && to >= from && to <= last)}
          onClick={() => onEdit((a) => deleteRange(a, track, from - 1, to - 1))}>{t("common.delete")}</button>
      </div>
      {others.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <select aria-label={t("annotate.other_track")} value={other} onChange={(e) => setOther(e.target.value === "" ? "" : Number(e.target.value))} className={clsx(input, "w-full")}>
            <option value="">{t("annotate.other_track")}</option>
            {others.map((k) => <option key={k} value={k}>{otherName(k)}</option>)}
          </select>
          <button type="button" className={btn} disabled={other === ""} title={t("annotate.merge_hint")}
            onClick={() => { if (other !== "" && onEdit((a) => mergeTracks(a, track, other))) setOther(""); }}>{t("annotate.merge")}</button>
          <button type="button" className={btn} disabled={other === ""} title={t("annotate.swap_hint")}
            onClick={() => { if (other !== "") onEdit((a) => swapFrom(a, track, other, frame)); }}>{t("annotate.swap_from_here")}</button>
        </div>
      )}
    </div>
  );
}

function TrackList({ anns, frame, frames, labelById, selected, onPick, onReview }: {
  anns: Ann[]; frame: number; frames: number; labelById: Map<number, Label>; selected: number | null;
  onPick: (track: number, firstFrame: number) => void; onReview: (track: number, accept: boolean) => void;
}) {
  const { t } = useTranslation();
  const byTrack = useMemo(() => tracks(anns), [anns]);
  const visible = new Set(shapesAt(anns, frame, byTrack).map((x) => x.ann.track_id));
  // the coverage of every track is only worked out again after an edit, not on every mouse move or frame
  const rows = useMemo(() => [...byTrack].map(([tid, ids]) => {
    const keys = ids.map((i) => anns[i]);
    const cover = [...coverage(anns, tid, byTrack)].filter((f) => f < Math.max(frames, 1)); // in frame order
    const first = cover[0] ?? keys[0].frame ?? 0, end = cover[cover.length - 1] ?? first;
    const body = keys.find((a) => !isOutside(a)) ?? keys[0];
    return { tid, label: body.label_id, length: cover.length, first, end, pending: keys.some((a) => a.status === "pending") };
  }), [anns, byTrack, frames]);
  return (
    <ul className="m-0 flex list-none flex-col gap-0.5 p-0" data-testid="track-list">
      {rows.map((r) => {
        const lb = labelById.get(r.label);
        return (
          <li key={r.tid} className="flex items-center gap-1">
            <button type="button" data-testid={`ann-track-${r.tid}`} onClick={() => onPick(r.tid, r.first)} title={t("annotate.track_span", { start: r.first + 1, end: r.end + 1, count: r.length })}
              className={clsx("flex h-8 min-w-0 flex-1 items-center gap-2 rounded-md px-2 text-left text-[13px]", r.tid === selected ? "bg-hover" : "hover:bg-hover", !visible.has(r.tid) && "opacity-50")}>
              <span className={clsx("h-2.5 w-2.5 shrink-0 rounded-sm", r.pending && "border border-dashed")} style={{ background: r.pending ? "transparent" : trackColor(r.tid), borderColor: trackColor(r.tid) }} />
              <span className="num shrink-0 text-xs">#{r.tid}</span>
              <span className="truncate">{lb?.name ?? r.label}</span>
              {r.pending && <span className="sr-only">{t("annotate.track_pending")}</span>}
              <span className="num ml-auto shrink-0 text-[11px] text-muted">{r.first + 1}–{r.end + 1}</span>
            </button>
            {r.pending && (
              <>
                <button type="button" onClick={() => onReview(r.tid, true)} aria-label={t("annotate.accept_track")} title={t("annotate.accept_track")} className="h-7 w-6 shrink-0 rounded text-xs text-accent hover:bg-hover">✓</button>
                <button type="button" onClick={() => onReview(r.tid, false)} aria-label={t("annotate.reject_track")} title={t("annotate.reject_track")} className="h-7 w-6 shrink-0 rounded text-xs text-red hover:bg-hover">✕</button>
              </>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** Classification projects: the image's single class. A model's pending suggestion is shown with its
 * confidence and top classes and can be accepted (A), rejected (X) or replaced by picking a class (1-9). */
function ClassPanel({ classes, anns, showPending, datasetId, task, onEdit, onPick, picked, onDone }: {
  classes: TagDef[]; anns: Ann[]; showPending: boolean; datasetId: number; task: string;
  onEdit: (fn: (a: Ann[]) => Ann[]) => void; onPick: (label: number) => void; picked?: number; onDone: () => void; // ``picked``: the class of a chosen stretch
}) {
  const { t } = useTranslation();
  const { accepted, pending } = imageClass(anns, classes);
  const byId = new Map(classes.map((c) => [c.id, c]));
  const chosen = new Set(picked != null ? [picked] : accepted.map((a) => a.label_id));
  const suggestion = showPending ? pending[0] : undefined;
  const top = (suggestion?.attributes?._top as [number, number][] | undefined) ?? [];
  const name = (id: number) => byId.get(id)?.name ?? `#${id}`;
  return (
    <section className="border-b border-line p-3" data-testid="class-panel">
      <h2 className="mt-0 mb-2 text-[13px] font-bold text-muted">{t("annotate.image_class", about(task))}</h2>
      {!classes.length && <p className="m-0 text-[13px] text-gold">{t("annotate.no_classes")} <Link to={`/data/${datasetId}`}>{t("data.edit_classes")}</Link></p>}
      {suggestion && (
        <div className="mb-3 rounded-lg border border-dashed border-blue p-2.5" data-testid="class-suggestion" role="status">
          <div className="text-xs text-muted">{t("annotate.model_suggests")}</div>
          <div className="mb-1 flex items-baseline gap-2">
            <span className="text-base font-bold">{name(suggestion.label_id)}</span>
            {suggestion.confidence != null && <span className="num text-sm text-muted">{(suggestion.confidence * 100).toFixed(1)}%</span>}
          </div>
          {top.length > 1 && (
            <div className="mb-2 text-xs text-muted">{top.map(([id, p]) => `${name(id)} ${(p * 100).toFixed(0)}%`).join(" · ")}</div>
          )}
          <div className="flex gap-2">
            <button type="button" onClick={() => onEdit((a) => chooseClass(a, suggestion.label_id))} title="A"
              className="h-8 flex-1 rounded-md bg-accent text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("annotate.accept")} <span className="text-xs opacity-70">A</span></button>
            <button type="button" onClick={() => onEdit(rejectPendingClass)} title="X"
              className="h-8 flex-1 rounded-md border border-line2 text-sm text-text hover:bg-hover">{t("annotate.reject")} <span className="text-xs text-muted">X</span></button>
          </div>
          <div className="mt-1.5 text-[11px] text-muted">{t("annotate.change_hint")}</div>
        </div>
      )}
      {accepted.length > 1 && <p role="alert" className="mt-0 mb-2 rounded-lg bg-gold-soft px-2.5 py-1.5 text-[13px] text-gold">{t("annotate.multiple_classes", { count: accepted.length, ...about(task) })}</p>}
      <div role="radiogroup" aria-label={t("annotate.image_class", about(task))} className="flex flex-col gap-0.5">
        {classes.map((c, i) => (
          <button key={c.id} type="button" role="radio" aria-checked={chosen.has(c.id)} onClick={() => onPick(c.id)}
            className={clsx("flex h-9 w-full items-center gap-2 rounded-md border px-2 text-left text-sm",
              chosen.has(c.id) ? "border-accent bg-accent-soft text-text" : "border-transparent text-text hover:bg-hover")}>
            <span className="num w-4 text-xs text-muted">{i < 9 ? i + 1 : ""}</span>
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: c.color }} />
            <span className="truncate">{c.name}</span>
            {suggestion?.label_id === c.id && <span className="ml-auto text-[11px] text-blue">{t("annotate.suggested")}</span>}
          </button>
        ))}
      </div>
      <button type="button" onClick={onDone} disabled={!canFinish(anns, classes)}
        className="mt-3 h-9 w-full rounded-md border border-line2 text-sm text-text hover:bg-hover disabled:opacity-40">{t("annotate.done_next")} <span className="text-xs text-muted">Enter</span></button>
    </section>
  );
}
