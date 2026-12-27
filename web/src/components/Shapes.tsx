/** The shapes of the annotation canvas and their list. An image can have thousands of them, so each part is drawn again only when
 * what it shows changed: a shape for itself, the names for the zoom and the place, nothing for a mouse move. */
import clsx from "clsx";
import { memo, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { create, useStore, type StoreApi } from "zustand";

import type { Ann, Label } from "../lib/annotate";
import { rotatedCorners, shapeBox } from "../lib/editor";
import { trackColor } from "../lib/tracking";
import { trackTrail } from "../lib/video";
import { Tag } from "./ui";

/** A shape on the canvas: its annotation, its place in the list of the page and a key that stays from frame to frame. */
export interface OnCanvas { ann: Ann; at: number; key: string }
/** The shape that is being dragged, with its outline as it is now. */
export interface Moving { at: number; geometry: number[] }
export interface View { s: number; ox: number; oy: number }

type Cursor = StoreApi<{ at: [number, number] | null }>;
export const newCursor = (): Cursor => create<{ at: [number, number] | null }>(() => ({ at: null }));
/** What follows the mouse. Only this is drawn again when it moves, not the page around it. */
export const AtCursor = ({ cursor, children }: { cursor: Cursor; children: (at: [number, number] | null) => ReactNode }) => children(useStore(cursor, (s) => s.at));

const placed = (x: OnCanvas, moving: Moving | null) => (moving?.at === x.at ? moving.geometry : x.ann.geometry);
/** A flagged shape is red; the others have the colour of their track or class. */
const colorOf = (a: Ann, labels: Map<number, Label>, byTrack: boolean) =>
  a.flag ? "var(--red)" : byTrack && a.track_id != null ? trackColor(a.track_id) : labels.get(a.label_id)?.color ?? "#999";

// widths and dashes are in pixels of the screen (non-scaling-stroke), so zooming leaves every outline as it is
const Outline = memo(function Outline({ ann: a, geometry: g, color, selected, start }: { ann: Ann; geometry: number[]; color: string; selected: boolean; start: boolean }) {
  const turned = a.shape_type === "rotated_box", poly = turned || a.shape_type === "polygon";
  const points = turned ? rotatedCorners(g) : g;
  const look = { fill: color, fillOpacity: selected ? 0.18 : poly ? 0.12 : 0.06, stroke: color, strokeWidth: selected ? 2.5 : 1.5, vectorEffect: "non-scaling-stroke",
    strokeDasharray: a.status === "pending" ? "6 4" : a.source === "interpolated" ? "2 3" : undefined, strokeLinejoin: "round" as const };
  return (
    <g>
      {poly ? <polygon points={points.join(" ")} data-testid={turned ? "rotated-box" : undefined} {...look} /> : <rect x={g[0]} y={g[1]} width={g[2]} height={g[3]} {...look} />}
      {start && <line x1={points[0]} y1={points[1]} x2={points[2]} y2={points[3]} stroke={color} strokeWidth={5} vectorEffect="non-scaling-stroke" pointerEvents="none" />}
    </g>
  );
});

export const Outlines = memo(function Outlines({ shapes, labels, byTrack, selected, moving, texts }: {
  shapes: OnCanvas[]; labels: Map<number, Label>; byTrack: boolean; selected: number; moving: Moving | null; texts: boolean;
}) {
  return shapes.map((x) => (
    <Outline key={x.key} ann={x.ann} geometry={placed(x, moving)} color={colorOf(x.ann, labels, byTrack)} selected={x.at === selected}
      start={x.ann.shape_type === "rotated_box" || (texts && x.ann.shape_type === "polygon")} /> // the side where the object or the text begins
  ));
});

const FEW = 300; // with no more shapes than this, each one shows its name
const ROOM = 24; // px on the screen that a shape needs for its name when there are more
const REACH = 400; // px that a name may be long: one that begins left of the canvas can still end on it

/** The shapes whose names are drawn: on the canvas, and with room for it when there are many. */
export function named(shapes: OnCanvas[], view: View, size: [number, number], selected: number, moving: Moving | null) {
  const out: { shape: OnCanvas; x: number; y: number }[] = [];
  for (const shape of shapes) {
    const [x, y, w] = shapeBox({ shape_type: shape.ann.shape_type, geometry: placed(shape, moving) });
    if (shape.at !== selected && shapes.length > FEW && w * view.s < ROOM) continue;
    const left = x * view.s + view.ox, top = y * view.s + view.oy;
    if (size[0] && (left < -REACH || left > size[0] || top < 0 || top > size[1] + 16)) continue;
    out.push({ shape, x, y });
  }
  return out;
}

const Name = memo(function Name({ x, y, s, color, children }: { x: number; y: number; s: number; color: string; children: string }) {
  return <text x={x} y={y - 4 / s} fill={color} fontSize={12 / s} fontWeight={600} paintOrder="stroke" stroke="rgba(0,0,0,.7)" strokeWidth={3 / s}>{children}</text>;
});

export const Names = memo(function Names({ shapes, labels, byTrack, ids, selected, moving, texts, view, size }: {
  shapes: OnCanvas[]; labels: Map<number, Label>; byTrack: boolean; ids: boolean; selected: number; moving: Moving | null; texts: boolean; view: View; size: [number, number];
}) {
  const { t } = useTranslation();
  const name = (a: Ann) => (texts ? String(a.attributes.text || "") || t("annotate.no_text") : String(labels.get(a.label_id)?.name ?? a.label_id))
    + (a.track_id != null && ids ? ` #${a.track_id}` : "") + (a.status === "pending" && a.confidence != null ? ` ${(a.confidence * 100).toFixed(0)}%` : "") + (a.flag ? ` · ${a.flag.toUpperCase()}` : "");
  return named(shapes, view, size, selected, moving).map(({ shape, x, y }) => (
    <Name key={shape.key} x={x} y={y} s={view.s} color={colorOf(shape.ann, labels, byTrack)}>{name(shape.ann)}</Name>
  ));
});

export const Trails = memo(function Trails({ shapes, anns, frame, length, tracks, labels, byTrack }: {
  shapes: OnCanvas[]; anns: Ann[]; frame: number; length: number; tracks: Map<number, number[]>; labels: Map<number, Label>; byTrack: boolean;
}) {
  return shapes.map(({ ann: a }) => {
    if (a.track_id == null) return null;
    const pts = trackTrail(anns, a.track_id, frame, length, tracks);
    if (pts.length < 2) return null;
    return <polyline key={a.track_id} data-testid={`trail-${a.track_id}`} points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke={byTrack ? trackColor(a.track_id) : labels.get(a.label_id)?.color ?? "#999"}
      strokeWidth={1.5} vectorEffect="non-scaling-stroke" strokeOpacity={0.8} strokeLinejoin="round" strokeLinecap="round" pointerEvents="none" />;
  });
});

const Row = memo(function Row({ ann: a, at, label, selected, hidden, texts, onPick }: {
  ann: Ann; at: number; label?: Label; selected: boolean; hidden: boolean; texts: boolean; onPick: (at: number) => void;
}) {
  const { t } = useTranslation();
  const pending = a.status === "pending";
  return ( // a row outside the window is not laid out
    <li style={{ contentVisibility: "auto", containIntrinsicSize: "auto 32px" }}>
      <button type="button" onClick={() => onPick(at)} className={clsx("flex h-8 w-full items-center gap-2 rounded-md px-2 text-left text-[13px]", selected ? "bg-hover" : "hover:bg-hover", hidden && "opacity-50")}>
        <span className={clsx("h-2.5 w-2.5 rounded-sm", pending && "border border-dashed")} style={{ background: pending ? "transparent" : label?.color, borderColor: label?.color }} />
        <span className={clsx("truncate", texts && !a.attributes.text && "text-gold")}>{texts ? String(a.attributes.text || "") || t("annotate.no_text") : label?.name ?? a.label_id}</span>
        {a.flag && <Tag tone="red">{a.flag.toUpperCase()}</Tag>}
        <span className="num ml-auto text-xs text-muted">{a.confidence != null ? `${(a.confidence * 100).toFixed(0)}%` : ""}</span>
      </button>
    </li>
  );
});

export const ObjectList = memo(function ObjectList({ shapes, labels, selected, showPending, texts, onPick }: {
  shapes: OnCanvas[]; labels: Map<number, Label>; selected: number; showPending: boolean; texts: boolean; onPick: (at: number) => void;
}) {
  return (
    <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
      {shapes.map((x) => <Row key={x.key} ann={x.ann} at={x.at} label={labels.get(x.ann.label_id)} selected={x.at === selected} hidden={!showPending && x.ann.status === "pending"} texts={texts} onPick={onPick} />)}
    </ul>
  );
});
