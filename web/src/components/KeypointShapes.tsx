/** The instances of the keypoint canvas and their list. Each is drawn again only when it changed itself: a crowd has thousands
 * of points, and dragging one of them moves nothing else. */
import clsx from "clsx";
import { memo, type PointerEvent as RPointerEvent } from "react";
import { useTranslation } from "react-i18next";

import type { Ann } from "../lib/annotate";
import { kpColor, pendingPoints, points, usable, type KpAttrs, type Skeleton } from "../lib/keypoints";
import { Tag } from "./ui";

/** One instance as edited here: the box and the per-point attributes (other attributes ride along). */
export interface Inst { ann: Ann; attrs: KpAttrs }
/** A deleted prediction of a video stays as a marker, so that importing poses again does not bring it back. */
export const gone = (x: Inst) => !!x.ann.attributes?._deleted;

/** ``active``: the chosen point of the selected instance, else null; ``corners``: the box can be resized. */
const Instance = memo(function Instance({ inst: it, n, s, sk, on, active, corners, movable, edges, names, onPoint, onBox, onCorner }: {
  inst: Inst; n: number; s: number; sk: Skeleton; on: boolean; active: number | null; corners: boolean; movable: boolean; edges: boolean; names: boolean;
  onPoint: (e: RPointerEvent, n: number, i: number) => void; onBox: (e: RPointerEvent, n: number) => void; onCorner: (e: RPointerEvent, n: number, corner: number) => void;
}) {
  const { t } = useTranslation();
  const [gx, gy, gw, gh] = it.ann.geometry, pts = points(it.attrs), r = 4 / s, stroke = 1.6 / s;
  return (
    <g data-testid="kpt-instance">
      <rect x={gx} y={gy} width={gw} height={gh} fill={on ? "#5bd1ff14" : "transparent"} stroke={on ? "#5bd1ff" : "#9aa4b2"} strokeWidth={stroke}
        strokeDasharray={usable(it.attrs) ? undefined : `${4 / s}`} onPointerDown={(e) => onBox(e, n)} style={{ cursor: movable ? "move" : undefined, pointerEvents: on ? "none" : undefined }} />
      <text x={gx + 2 / s} y={gy - 3 / s} fontSize={11 / s} fill={on ? "#5bd1ff" : "#9aa4b2"} className="pointer-events-none select-none">#{it.ann.track_id ?? n + 1}</text>
      {edges && sk.edges.map(([a, b], j) => (pts[a]?.v && pts[b]?.v ? (
        <line key={j} x1={pts[a].x} y1={pts[a].y} x2={pts[b].x} y2={pts[b].y} stroke={kpColor(a)} strokeWidth={stroke}
          strokeDasharray={pts[a].state === "pending" || pts[b].state === "pending" ? `${3 / s}` : undefined} opacity={0.85} className="pointer-events-none" />
      ) : null))}
      {pts.map((p, i) => (p.v ? (
        <g key={i} data-testid={`kpt-point-${n}-${i}`} data-v={p.v} data-state={p.state}>
          <circle cx={p.x} cy={p.y} r={(i === active ? 1.6 : 1) * r}
            fill={p.v === 2 && p.state !== "pending" ? kpColor(i) : "#0b0d10"} stroke={p.state === "pending" ? "#5bd1ff" : kpColor(i)}
            strokeWidth={(p.state === "pending" ? 2 : 1.6) / s} strokeDasharray={p.state === "pending" ? `${2 / s}` : undefined}
            style={{ cursor: "grab" }} onPointerDown={(e) => onPoint(e, n, i)}>
            <title>{`${i + 1}. ${sk.keypoints[i]} · ${t(`kpt.v${p.v}`)}${p.state ? ` · ${t(`kpt.state_${p.state}`)}` : ""}${p.conf != null ? ` · ${p.conf.toFixed(2)}` : ""}`}</title>
          </circle>
          {(names || i === active) && <text x={p.x + 5 / s} y={p.y - 4 / s} fontSize={10 / s} fill="#fff" stroke="#000" strokeWidth={0.4 / s} className="pointer-events-none select-none">{sk.keypoints[i]}</text>}
        </g>
      ) : null))}
      {corners && [0, 1, 2, 3].map((c) => (
        <rect key={c} x={(c % 2 ? gx + gw : gx) - 4 / s} y={(c < 2 ? gy : gy + gh) - 4 / s} width={8 / s} height={8 / s} fill="#5bd1ff"
          style={{ cursor: c === 0 || c === 3 ? "nwse-resize" : "nesw-resize" }} onPointerDown={(e) => onCorner(e, n, c)} data-testid={`kpt-corner-${c}`} />
      ))}
    </g>
  );
});

/** All instances but the selected one, or that one alone: it has a picture of its own above the others, so that moving it paints
 * nothing else again. */
export const Instances = memo(function Instances({ insts, sel, active = null, box, ...rest }: {
  insts: Inst[]; sel: number | null; active?: number | null; box: boolean; s: number; sk: Skeleton; edges: boolean; names: boolean;
  onPoint: (e: RPointerEvent, n: number, i: number) => void; onBox: (e: RPointerEvent, n: number) => void; onCorner: (e: RPointerEvent, n: number, corner: number) => void;
}) {
  const chosen = active != null;
  return (
    <g opacity={chosen || sel == null ? 1 : 0.55}>
      {insts.map((x, n) => {
        if (gone(x)) return null;
        if ((n === sel) === chosen) return <Instance key={n} inst={x} n={n} on={chosen} active={active} corners={box && chosen} movable={box} {...rest} />;
        if (chosen) return null;
        const [gx, gy, gw, gh] = x.ann.geometry; // its box is taken hold of here, in its turn: it must not cover smaller ones inside
        return <rect key={n} x={gx} y={gy} width={gw} height={gh} fill="transparent" onPointerDown={(e) => rest.onBox(e, n)} style={{ cursor: box ? "move" : undefined }} />;
      })}
    </g>
  );
});

const Row = memo(function Row({ inst: it, n, total, selected, onPick, onRemove }: { inst: Inst; n: number; total: number; selected: boolean; onPick: (n: number) => void; onRemove: (n: number) => void }) {
  const { t } = useTranslation();
  const placed = points(it.attrs).filter((p) => p.v).length, pend = pendingPoints(it.attrs), id = it.ann.track_id ?? n + 1;
  return ( // a row outside the window is not laid out
    <li className="flex items-center gap-1" style={{ contentVisibility: "auto", containIntrinsicSize: "auto 32px" }}>
      <button type="button" onClick={() => onPick(n)} className={clsx("flex h-8 flex-1 items-center gap-2 rounded-md px-2 text-left", selected ? "bg-hover" : "hover:bg-hover/60")}>
        <span>#{id}</span>
        <span className="num text-xs text-muted">{placed}/{total}</span>
        {pend > 0 && <Tag tone="blue">{pend}?</Tag>}
        {!usable(it.attrs) && <span className="text-xs text-gold">{t("kpt.not_usable")}</span>}
      </button>
      <button type="button" onClick={() => onRemove(n)} aria-label={t("kpt.delete_instance", { n: id })} className="h-8 w-8 rounded-md text-muted hover:bg-hover">×</button>
    </li>
  );
});

export const InstanceList = memo(function InstanceList({ insts, sel, ...rest }: { insts: Inst[]; sel: number | null; total: number; onPick: (n: number) => void; onRemove: (n: number) => void }) {
  return (
    <ul className="m-0 flex list-none flex-col gap-0.5 p-0" data-testid="kpt-instances">
      {insts.map((x, n) => (gone(x) ? null : <Row key={n} inst={x} n={n} selected={sel === n} {...rest} />))}
    </ul>
  );
});
