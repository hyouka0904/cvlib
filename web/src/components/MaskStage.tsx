import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as RPointerEvent, type ReactNode } from "react";

import { changedPart, histogram, maskRgba, palette, polygonPixels, strokePixels, type Part } from "../lib/semseg";

/** How a region is chosen: click a polygon, paint with a brush, or click an object (Segment Anything). */
export type MaskShape = "polygon" | "brush" | "smart";
export const SHAPES: MaskShape[] = ["polygon", "brush", "smart"];
export const SHAPE_KEYS: Record<MaskShape, string> = { polygon: "p", brush: "b", smart: "g" };
export const MAX_BRUSH = 200;
const BRUSH_KEY = "cvlib.mask.brush";

export interface Size { w: number; h: number }
type Click = [number, number, number]; // x, y, part of the object?

/** Whether a key press goes to a field that takes text (radios, checkboxes and sliders leave the keys to the editor). */
export function typesText(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el || !el.tagName) return false;
  if (el.isContentEditable || el.tagName === "TEXTAREA" || el.tagName === "SELECT") return true;
  if (el.tagName !== "INPUT") return false;
  return !["checkbox", "radio", "range", "button", "color", "file"].includes((el as HTMLInputElement).type);
}

/** Choosing a region of a picture with a polygon, a brush or Segment Anything. ``region`` is what is chosen and waits to be
 * applied; a brush stroke goes to ``onStroke`` at once. */
export function useRegion({ size, assist, onStroke, onMessage }: {
  size: Size | null; assist: (clicks: Click[], box: number[] | null) => Promise<Uint8Array>; onStroke: (region: Uint8Array) => void; onMessage: (m: string) => void;
}) {
  const [shape, setShapeState] = useState<MaskShape>("polygon");
  const [brush, setBrushState] = useState(() => Math.min(MAX_BRUSH, Math.max(1, Number(localStorage.getItem(BRUSH_KEY)) || 24)));
  const [path, setPath] = useState<number[] | null>(null); // the brush stroke being drawn
  const [clicks, setClicks] = useState<Click[]>([]);
  const [dragBox, setDragBox] = useState<number[] | null>(null); // a box being drawn or used
  const [smart, setSmart] = useState<Uint8Array | null>(null);
  const [busy, setBusy] = useState(false);
  const [points, setPoints] = useState<number[]>([]);
  const [closed, setClosed] = useState(false);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const asked = useRef(0); // only the answer to the last question counts
  const dragging = useRef<{ x: number; y: number } | null>(null);

  const setBrush = (v: number) => { const n = Math.min(MAX_BRUSH, Math.max(1, Math.round(v))); setBrushState(n); localStorage.setItem(BRUSH_KEY, String(n)); };
  const reset = useCallback(() => {
    asked.current++;
    dragging.current = null;
    setPoints([]); setClosed(false); setPath(null); setClicks([]); setDragBox(null); setSmart(null); setBusy(false);
  }, []);
  const setShape = (x: MaskShape) => { reset(); setShapeState(x); };
  const region = useMemo(() => {
    if (shape === "smart") return smart;
    return closed && size ? polygonPixels(points, size.w, size.h) : null;
  }, [shape, smart, closed, points, size]);

  const ask = (next: Click[], box: number[] | null) => {
    setClicks(next); setDragBox(box);
    const n = ++asked.current;
    if (!next.length && !box) { setSmart(null); setBusy(false); return; }
    setBusy(true); onMessage("");
    assist(next, box).then(
      (m) => { if (asked.current === n) { setSmart(m); setBusy(false); } },
      (e) => { if (asked.current === n) { setSmart(null); setBusy(false); onMessage(e instanceof Error ? e.message : String(e)); } });
  };

  const down = (e: RPointerEvent<SVGSVGElement>, x: number, y: number, s: number) => {
    if (e.button !== 0 && !(shape === "smart" && e.button === 2)) return;
    if (shape === "brush") { e.currentTarget.setPointerCapture?.(e.pointerId); setPath([x, y]); return; }
    if (shape === "smart") {
      if (e.button === 2 || e.altKey) { if (clicks.length || dragBox) ask([...clicks, [x, y, 0]], dragBox); return; }
      e.currentTarget.setPointerCapture?.(e.pointerId);
      dragging.current = { x, y };
      return;
    }
    if (closed) return;
    if (points.length >= 6 && Math.hypot((points[0] - x) * s, (points[1] - y) * s) < 9) { setClosed(true); return; }
    setPoints((p) => [...p, Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
  };
  const move = (x: number, y: number, s: number) => {
    setHover([x, y]);
    if (path) setPath((p) => (p && Math.hypot(p[p.length - 2] - x, p[p.length - 1] - y) >= 0.5 ? [...p, x, y] : p));
    const from = dragging.current;
    if (from && Math.hypot(from.x - x, from.y - y) * s > 6) setDragBox([Math.min(from.x, x), Math.min(from.y, y), Math.max(from.x, x), Math.max(from.y, y)]);
  };
  const up = (x: number, y: number, s: number) => {
    if (path && size) { onStroke(strokePixels([...path, x, y], brush, size.w, size.h)); reset(); return; }
    const from = dragging.current;
    dragging.current = null;
    if (!from) return;
    if (Math.hypot(from.x - x, from.y - y) * s > 6 && x !== from.x && y !== from.y) ask([], [Math.min(from.x, x), Math.min(from.y, y), Math.max(from.x, x), Math.max(from.y, y)]);
    else ask([...clicks, [from.x, from.y, 1]], dragBox);
  };
  const close = () => { if (points.length >= 6) setClosed(true); };

  /** Keys of the selection; true when the key was used. Enter is used while a selection is not finished yet. */
  const key = (e: KeyboardEvent): boolean => {
    const k = e.key.toLowerCase();
    if (e.key === "Enter" && !region) {
      if (busy || path) return true;
      if (points.length >= 6) { setClosed(true); return true; }
      return false;
    }
    if (e.key === "Escape") { reset(); return true; }
    if (e.key === "Backspace" && shape === "smart" && (clicks.length || dragBox)) { e.preventDefault(); if (clicks.length) ask(clicks.slice(0, -1), dragBox); else ask([], null); return true; }
    if (e.key === "Backspace" && points.length && !closed) { e.preventDefault(); setPoints((p) => p.slice(0, -2)); return true; }
    const byKey = SHAPES.find((x) => SHAPE_KEYS[x] === k);
    if (byKey && !e.shiftKey) { setShape(byKey); return true; }
    if (e.key === "[" || e.key === "]") { setBrush(e.key === "]" ? Math.max(brush + 1, brush * 1.25) : Math.min(brush - 1, brush / 1.25)); return true; }
    return false;
  };
  return { shape, setShape, brush, setBrush, region, busy, reset, key, close, down, move, up, leave: () => setHover(null), path, clicks, dragBox, points, closed, hover };
}
export type Region = ReturnType<typeof useRegion>;

/** What a selection would change is shown in white. */
export const PREVIEW = new Map([[1, "#ffffff"]]);

/** A mask in its colours over the image. After an edit only the part that changed is drawn again: a photo has millions of pixels. */
export function Layer({ mask, colors, size, testId, className, style }: { mask: Uint8Array | null; colors: Map<number, string>; size: Size; testId?: string; className?: string; style?: CSSProperties }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawn = useRef<{ mask: Uint8Array; lut: Uint32Array; ctx: CanvasRenderingContext2D } | null>(null);
  useEffect(() => { drawn.current = null; }, [size.w, size.h]); // the canvas was emptied
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const { w, h } = size;
    if (!mask || mask.length !== w * h) {
      if (drawn.current) ctx.clearRect(0, 0, w, h);
      drawn.current = null;
      return;
    }
    const lut = palette(colors), was = drawn.current;
    const same = was?.ctx === ctx && histogram(was.mask).every((n, v) => !n || lut[v] === was.lut[v]);
    const part = same && was.mask === mask ? null : same ? changedPart(was.mask, mask, w, h) : ([0, 0, w, h] as Part);
    if (part) ctx.putImageData(new ImageData(maskRgba(mask, lut, w, part) as Uint8ClampedArray<ArrayBuffer>, part[2], part[3]), part[0], part[1]);
    drawn.current = { mask, lut, ctx };
  }, [mask, colors, size]);
  const empty = !mask || histogram(mask)[0] === mask.length; // an empty layer costs as much as a full one while it is shown
  return <canvas ref={ref} width={size.w} height={size.h} data-testid={testId} className={clsx("pointer-events-none absolute inset-0 h-full w-full", className, empty && "hidden")} style={{ imageRendering: "pixelated", ...style }} />;
}

/** The image with its layers (``children``) and the selection being made. */
export function MaskStage({ r, size, src, alt, zoom, color, canStart, onPick, children, footer }: {
  r: Region; size: Size; src: string; alt: string; zoom: number; color: string; children: ReactNode; footer?: ReactNode;
  canStart?: () => boolean; onPick?: (x: number, y: number) => void;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: 800, h: 600 });
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const s = Math.max(Math.min((box.w - 24) / size.w, (box.h - 24) / size.h), 0.01) * zoom;
  const at = (e: RPointerEvent<SVGSVGElement>): [number, number] => {
    const b = e.currentTarget.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - b.left) / s, 0), size.w), Math.min(Math.max((e.clientY - b.top) / s, 0), size.h)];
  };
  const stroke = 2 / s;
  const { shape, path, brush, hover, dragBox, clicks, points, closed } = r;
  return (
    <div ref={wrap} className="relative min-h-0 min-w-0 flex-1 overflow-auto bg-[#0b0d10]" data-testid="mask-stage">
      <div className="relative m-3" style={{ width: size.w * s, height: size.h * s }}>
        <img src={src} alt={alt} draggable={false} className="absolute inset-0 h-full w-full select-none" style={{ imageRendering: s > 2 ? "pixelated" : "auto" }} />
        {children}
        <svg viewBox={`0 0 ${size.w} ${size.h}`} className="absolute inset-0 h-full w-full cursor-crosshair will-change-transform" data-testid="mask-canvas" // a layer of its own: the masks below are not painted again for the mouse
          onPointerDown={(e) => {
            if (e.button === 2 && shape !== "smart") { onPick?.(...at(e)); return; }
            if (canStart && !canStart()) return;
            r.down(e, ...at(e), s);
          }}
          onPointerMove={(e) => r.move(...at(e), s)} onPointerUp={(e) => r.up(...at(e), s)} onPointerCancel={r.reset} onPointerLeave={r.leave}
          onContextMenu={(e) => { if (shape === "smart" || onPick) e.preventDefault(); }} onDoubleClick={r.close}>
          {path && <polyline points={(path.length === 2 ? [...path, path[0] + 0.01, path[1]] : path).join(" ")} fill="none" stroke={color} strokeOpacity={0.6} strokeWidth={brush} strokeLinecap="round" strokeLinejoin="round" data-testid="mask-stroke" />}
          {shape === "brush" && hover && <circle cx={hover[0]} cy={hover[1]} r={brush / 2} fill="none" stroke={color} strokeWidth={stroke} />}
          {shape === "smart" && dragBox && <rect x={dragBox[0]} y={dragBox[1]} width={dragBox[2] - dragBox[0]} height={dragBox[3] - dragBox[1]} fill="none" stroke={color} strokeWidth={stroke} strokeDasharray={`${6 / s}`} />}
          {shape === "smart" && clicks.map(([x, y, inside], i) => <circle key={i} cx={x} cy={y} r={5 / s} fill={inside ? "#2ecc71" : "#ff5b5b"} stroke="#fff" strokeWidth={1.5 / s} data-testid="mask-click" />)}
          {points.length > 0 && (
            <>
              <polygon points={points.join(" ")} fill={closed ? "none" : `${color}33`} stroke={color} strokeWidth={stroke} />
              {!closed && hover && <polyline points={`${points[points.length - 2]},${points[points.length - 1]} ${hover[0]},${hover[1]}`} stroke={color} strokeWidth={stroke} strokeDasharray={`${4 / s}`} fill="none" />}
              {Array.from({ length: points.length / 2 }, (_, i) => <circle key={i} cx={points[2 * i]} cy={points[2 * i + 1]} r={(i === 0 ? 5 : 3) / s} fill={i === 0 ? color : "#fff"} stroke="#000" strokeWidth={1 / s} />)}
            </>
          )}
        </svg>
      </div>
      {footer}
    </div>
  );
}

/** Radio buttons in the header of a mask editor. */
export function Choice<T extends string>({ label, value, options, onChange, text, title }: {
  label: string; value: T; options: readonly T[]; onChange: (v: T) => void; text: (v: T) => string; title: (v: T) => string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex overflow-hidden rounded-lg border border-line2">
      {options.map((x) => (
        <button key={x} type="button" role="radio" aria-checked={value === x} title={title(x)} onClick={() => onChange(x)}
          className={clsx("h-9 px-3 text-[13px]", value === x ? "bg-hover text-text" : "text-muted hover:text-text")}>{text(x)}</button>
      ))}
    </div>
  );
}
