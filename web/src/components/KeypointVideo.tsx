// The parts of the keypoint editor that only videos have: the frame bar and the tracks panel.
import clsx from "clsx";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import type { KeypointFrames } from "../lib/annotate";
import { trackColor } from "../lib/tracking";
import { fmtTime } from "../lib/video";
import { compactCls } from "./ui";

/** The nearest labelled frame before / after ``frame`` (``pending``: with a point to review). */
export function neighbourFrame(frames: KeypointFrames["frames"], frame: number, dir: 1 | -1, pending = false): number | null {
  const list = frames.filter((f) => (!pending || f.pending > 0) && (dir > 0 ? f.frame > frame : f.frame < frame));
  return list.length ? list[dir > 0 ? 0 : list.length - 1].frame : null;
}

/** Frame slider with a mark per labelled frame: green = confirmed points, blue = points to review, grey = boxes only. */
export function FrameBar({ frames, fps, frame, index, track, onSeek }: {
  frames: number; fps: number; frame: number; index: KeypointFrames; track: number | null; onSeek: (f: number) => void;
}) {
  const { t } = useTranslation();
  const span = index.tracks.find((x) => x.track_id === track);
  const jump = (f: number | null) => { if (f != null) onSeek(f); };
  const w = Math.max(frames, 1);
  return (
    <div className="flex shrink-0 flex-col gap-1 border-t border-line bg-panel px-3 py-2" data-testid="kpt-frames">
      <svg viewBox={`0 0 ${w} 10`} preserveAspectRatio="none" className="h-2.5 w-full cursor-pointer rounded bg-hover" aria-hidden
        onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); onSeek(Math.min(frames - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * frames)))); }}>
        {span && <rect x={span.first} y={8} width={span.last - span.first + 1} height={2} fill={trackColor(span.track_id)} />}
        {index.frames.map((f) => <rect key={f.frame} x={f.frame} y={0} width={1} height={7} fill={f.pending ? "var(--blue)" : f.usable ? "var(--accent)" : "var(--muted)"} />)}
        <rect x={frame} y={0} width={Math.max(1, w / 400)} height={10} fill="#fff" />
      </svg>
      <div className="flex items-center gap-2 text-xs">
        <button type="button" className={compactCls} onClick={() => onSeek(Math.max(0, frame - 1))} disabled={frame <= 0} aria-label={t("kpt.prev_frame")} title={`${t("kpt.prev_frame")} (,)`}>◀</button>
        <button type="button" className={compactCls} onClick={() => onSeek(Math.min(frames - 1, frame + 1))} disabled={frame >= frames - 1} aria-label={t("kpt.next_frame")} title={`${t("kpt.next_frame")} (.)`}>▶</button>
        <input type="range" min={0} max={Math.max(0, frames - 1)} value={frame} onChange={(e) => onSeek(Number(e.target.value))} aria-label={t("kpt.frame")} className="min-w-0 flex-1" />
        <span className="num w-36 text-right text-muted" data-testid="kpt-frame">{frame} / {frames - 1} · {fmtTime(frame, fps)}</span>
        <button type="button" className={compactCls} onClick={() => jump(neighbourFrame(index.frames, frame, -1))} disabled={neighbourFrame(index.frames, frame, -1) == null}>{t("kpt.prev_labelled")}</button>
        <button type="button" className={compactCls} onClick={() => jump(neighbourFrame(index.frames, frame, 1))} disabled={neighbourFrame(index.frames, frame, 1) == null}>{t("kpt.next_labelled")}</button>
        <button type="button" className={compactCls} onClick={() => jump(neighbourFrame(index.frames, frame, 1, true))} disabled={neighbourFrame(index.frames, frame, 1, true) == null} title="N">{t("kpt.next_pending")}</button>
      </div>
    </div>
  );
}

export type TrackScope = "frame" | "rest" | "all";

/** Tracks of the video (a click goes to the track's first frame) and the Track ID of the selected instance. */
export function TracksPanel({ index, selected, frame, onSeek, onChange, onCopy, canCopy }: {
  index: KeypointFrames; selected: number | null | undefined; frame: number; onSeek: (f: number, track: number) => void;
  onChange: (to: number, scope: TrackScope) => void; onCopy: () => void; canCopy: boolean;
}) {
  const { t } = useTranslation();
  const [to, setTo] = useState("");
  const [scope, setScope] = useState<TrackScope>("rest");
  const target = to.trim() === "" ? NaN : Number(to);
  const ok = Number.isInteger(target) && target >= 0 && target !== selected;
  return (
    <section className="border-b border-line p-3" data-testid="kpt-tracks">
      <h3 className="mt-0 mb-2 flex text-xs font-semibold tracking-wide text-muted uppercase">{t("kpt.tracks")}<span className="num ml-auto">{index.tracks.length}</span></h3>
      <ul className="m-0 flex max-h-40 list-none flex-col gap-0.5 overflow-y-auto p-0">
        {index.tracks.map((x) => (
          <li key={x.track_id}>
            <button type="button" onClick={() => onSeek(frame >= x.first && frame <= x.last ? frame : x.first, x.track_id)}
              className={clsx("flex h-7 w-full items-center gap-2 rounded-md px-2 text-left", x.track_id === selected ? "bg-hover" : "hover:bg-hover/60")}>
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: trackColor(x.track_id) }} />
              <span>#{x.track_id}</span>
              <span className="num text-xs text-muted">{x.first}–{x.last}</span>
              {x.pending > 0 && <span className="num ml-auto text-xs text-blue">{x.pending}?</span>}
            </button>
          </li>
        ))}
      </ul>
      <button type="button" onClick={onCopy} disabled={!canCopy} title={`${t("kpt.copy_hint")} (C)`} className={clsx(compactCls, "mt-2")}>{t("kpt.copy")}</button>
      {selected != null && (
        <form className="mt-3 flex flex-wrap items-center gap-2 text-xs" onSubmit={(e) => { e.preventDefault(); if (ok) { onChange(target, scope); setTo(""); } }}>
          <label className="flex items-center gap-1.5">{t("kpt.change_id", { id: selected })}
            <input value={to} onChange={(e) => setTo(e.target.value)} inputMode="numeric" aria-label={t("kpt.new_id")} className={clsx(compactCls, "w-16")} />
          </label>
          <select value={scope} onChange={(e) => setScope(e.target.value as TrackScope)} aria-label={t("kpt.scope")} className={compactCls}>
            {(["frame", "rest", "all"] as const).map((s) => <option key={s} value={s}>{t(`kpt.scope_${s}`)}</option>)}
          </select>
          <button type="submit" disabled={!ok} className={compactCls}>{t("kpt.change")}</button>
          <p className="m-0 text-muted">{t("kpt.change_hint")}</p>
        </form>
      )}
    </section>
  );
}
