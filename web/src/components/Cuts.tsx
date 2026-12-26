import clsx from "clsx";
import { useState, type PointerEvent as RPointerEvent } from "react";
import { useTranslation } from "react-i18next";

import type { Ann, TagDef } from "../lib/annotate";
import { cutsOf, moveCut } from "../lib/cuts";
import { fmtTime } from "../lib/video";

/** A stretch being marked: its first frame and, once set, its last. */
export interface Mark { first: number; last: number | null }

const colorOf = (classes: TagDef[], id: number) => classes.find((c) => c.id === id)?.color ?? "#999";

/** The labelled stretches of a video along its length: click one to choose it, drag its ends to move them. */
export function CutsLane({ anns, classes, frames, frame, mark, selected, onSelect, onSeek, onEdit }: {
  anns: Ann[]; classes: TagDef[]; frames: number; frame: number; mark: Mark | null; selected: number | null;
  onSelect: (start: number | null) => void; onSeek: (f: number) => void; onEdit: (fn: (a: Ann[]) => Ann[]) => void;
}) {
  const { t } = useTranslation();
  const [drag, setDrag] = useState<{ start: number; side: 0 | 1; to: number } | null>(null);
  const n = Math.max(frames, 1);
  const place = (first: number, last: number) => ({ left: `${(first / n) * 100}%`, width: `max(3px, ${((last - first + 1) / n) * 100}%)` });
  const at = (e: { clientX: number; currentTarget: Element }) => {
    const r = (e.currentTarget.closest("[data-lane]") ?? e.currentTarget).getBoundingClientRect();
    return Math.max(0, Math.min(n - 1, Math.floor(((e.clientX - r.left) / Math.max(r.width, 1)) * n)));
  };
  const shown = cutsOf(drag ? moveCut(anns, drag.start, drag.side, drag.to) : anns);
  const edge = (start: number, side: 0 | 1) => ({
    onPointerDown: (e: RPointerEvent) => { e.stopPropagation(); e.currentTarget.setPointerCapture?.(e.pointerId); setDrag({ start, side, to: at(e) }); },
    onPointerMove: (e: RPointerEvent) => { if (drag) { const to = at(e); setDrag({ ...drag, to }); onSeek(to); } },
    onPointerUp: (e: RPointerEvent) => {
      e.stopPropagation();
      if (!drag) return;
      const next = cutsOf(moveCut(anns, drag.start, drag.side, drag.to)), k = cutsOf(anns).findIndex((c) => c.geometry[0] === drag.start);
      onEdit((a) => moveCut(a, drag.start, drag.side, drag.to));
      onSelect(next[k]?.geometry[0] ?? null); // a stretch is known by its first frame, which may have moved
      setDrag(null);
    },
    onClick: (e: { stopPropagation: () => void }) => e.stopPropagation(),
  });
  return (
    <div data-lane data-testid="cuts-lane" className="relative h-7 cursor-pointer touch-none rounded bg-inner" role="group" aria-label={t("cuts.title")}
      onClick={(e) => { onSelect(null); onSeek(at(e)); }}>
      {shown.map((c, k) => {
        const start = cutsOf(anns)[k]?.geometry[0], on = start === selected, color = colorOf(classes, c.label_id), name = classes.find((x) => x.id === c.label_id)?.name ?? `#${c.label_id}`;
        return (
          <div key={k} className={clsx("absolute top-1 h-5 rounded-sm", on && "z-10 outline-2 outline-text")} style={place(c.geometry[0], c.geometry[1])}>
            <button type="button" aria-pressed={on} title={`${name} ${c.geometry[0] + 1}–${c.geometry[1] + 1}`} aria-label={`${name} ${c.geometry[0] + 1}–${c.geometry[1] + 1}`}
              onClick={(e) => { e.stopPropagation(); onSelect(start); onSeek(at(e)); }}
              className={clsx("h-full w-full overflow-hidden rounded-sm border px-1 text-left text-[11px] leading-none font-semibold text-black", c.status === "pending" && "border-dashed opacity-60")}
              style={{ background: color, borderColor: color }}><span className="truncate">{name}{c.status === "pending" ? "?" : ""}</span></button>
            {on && ([0, 1] as const).map((side) => (
              <div key={side} {...edge(start, side)} data-testid={`cut-edge-${side}`} className={clsx("absolute top-0 h-full w-2 cursor-ew-resize touch-none bg-text", side ? "-right-1" : "-left-1")} />
            ))}
          </div>
        );
      })}
      {mark && <div data-testid="cut-mark" className="pointer-events-none absolute top-0 h-7 border-x-2 border-gold bg-gold/25" style={place(Math.min(mark.first, mark.last ?? frame), Math.max(mark.first, mark.last ?? frame))} />}
      <div className="pointer-events-none absolute -top-0.5 z-20 h-8 w-0.5 bg-text" style={{ left: `${((frame + 0.5) / n) * 100}%` }} />
    </div>
  );
}

/** Marking stretches and the list of them, beside the video. */
export function CutsPanel({ anns, classes, fps, mark, selected, onMark, onSelect, onSeek, onAccept, onRemove }: {
  anns: Ann[]; classes: TagDef[]; fps: number; mark: Mark | null; selected: number | null; onMark: (side: 0 | 1) => void;
  onSelect: (start: number | null) => void; onSeek: (f: number) => void; onAccept: (start: number) => void; onRemove: (start: number) => void;
}) {
  const { t } = useTranslation();
  const cuts = cutsOf(anns);
  const btn = "h-8 flex-1 rounded-md border border-line2 text-[13px] text-text hover:bg-hover";
  return (
    <section className="border-b border-line p-3" data-testid="cuts-panel">
      <h2 className="mt-0 mb-1 text-[13px] font-bold text-muted">{t("cuts.title")}{cuts.length > 0 && <span className="num"> · {cuts.length}</span>}</h2>
      <p className="mt-0 mb-2 text-xs text-muted" role="status">
        {selected != null ? t("cuts.change") : mark ? t(mark.last == null ? "cuts.marking" : "cuts.marked", { from: mark.first + 1, to: (mark.last ?? 0) + 1 }) : t("cuts.hint")}
      </p>
      <div className="flex gap-2">
        <button type="button" onClick={() => onMark(0)} title="I" className={clsx(btn, mark && selected == null && "border-gold text-gold")}>{t("cuts.start")} <span className="text-xs text-muted">I</span></button>
        <button type="button" onClick={() => onMark(1)} title="O" disabled={selected == null && !mark} className={clsx(btn, "disabled:opacity-40")}>{t("cuts.end")} <span className="text-xs text-muted">O</span></button>
      </div>
      {cuts.length > 0 && (
        <ul className="mt-2 mb-0 flex max-h-72 list-none flex-col gap-0.5 overflow-y-auto p-0">
          {cuts.map((c) => {
            const [first, last] = c.geometry, name = classes.find((x) => x.id === c.label_id)?.name ?? `#${c.label_id}`;
            return (
              <li key={first} className={clsx("flex items-center gap-1 rounded-md border px-1", first === selected ? "border-accent bg-accent-soft" : "border-transparent hover:bg-hover")}>
                <button type="button" onClick={() => { onSelect(first); onSeek(first); }} aria-current={first === selected} className="flex h-8 min-w-0 flex-1 items-center gap-2 text-left text-[13px] text-text">
                  <span className={clsx("h-2.5 w-2.5 shrink-0 rounded-sm border", c.status === "pending" && "border-dashed")} style={{ background: c.status === "pending" ? "transparent" : colorOf(classes, c.label_id), borderColor: colorOf(classes, c.label_id) }} />
                  <span className="truncate">{name}</span>
                  {c.status === "pending" && c.confidence != null && <span className="num text-xs text-blue">{(c.confidence * 100).toFixed(0)}%</span>}
                  <span className="num ml-auto text-xs text-muted" title={`${first + 1}–${last + 1}`}>{fmtTime(first, fps)}–{fmtTime(last, fps)}</span>
                </button>
                {c.status === "pending" && <button type="button" onClick={() => onAccept(first)} aria-label={t("cuts.accept", { name })} className="h-7 w-6 text-accent">✓</button>}
                <button type="button" onClick={() => onRemove(first)} aria-label={t("cuts.remove", { name })} className="h-7 w-6 text-muted hover:text-red">×</button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
