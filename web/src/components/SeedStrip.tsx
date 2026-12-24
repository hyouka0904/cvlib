import { useTranslation } from "react-i18next";

import type { StudyTable } from "../lib/api";

const ROW = 34;

/** Equal values above and below each other instead of on top: 0, -8, 8, and again. */
const stacked = (before: number) => [0, -8, 8][before % 3];

/** Every seed of every variant on one scale: a dot for a training, a line for the mean, a band for its 95% interval. The
 * table above holds the same numbers. */
export function SeedStrip({ table }: { table: StudyTable }) {
  const { t } = useTranslation();
  const m = table.metrics[0];
  const rows = table.rows.filter((r) => r.values[table.metric]?.length);
  if (!m || rows.length === 0) return null;
  const k = m.percent ? 100 : 1;
  const all = rows.flatMap((r) => r.values[m.name]);
  let [lo, hi] = [Math.min(...all), Math.max(...all)];
  const range = hi - lo || Math.abs(hi) * 0.05 || 1;
  // room for the intervals, unless a very wide one would press the dots together
  const ends = rows.flatMap((r) => [r.metrics[m.name].low ?? lo, r.metrics[m.name].high ?? hi]);
  [lo, hi] = [Math.min(lo - range * 0.1, Math.max(Math.min(...ends), lo - range)), Math.max(hi + range * 0.1, Math.min(Math.max(...ends), hi + range))];
  // in percent of the width, so dots and text keep their size on every screen
  const at = (v: number) => 2 + ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 96;
  const x = (v: number) => `${at(v)}%`;
  const text = (v: number) => (v * k).toFixed(m.digits);
  const ticks = [0, 1, 2, 3, 4].map((i) => lo + ((hi - lo) * (i + 0.5)) / 5);
  const base = rows.find((r) => r.baseline)?.metrics[m.name]?.mean;
  return (
    <figure className="m-0" aria-label={t("study.strip", { metric: m.name })}>
      <div className="grid grid-cols-[fit-content(200px)_1fr] items-center gap-x-3 text-sm">
        {rows.map((r) => {
          const s = r.metrics[m.name];
          const used = r.jobs.filter((j) => j.used && j.value != null);
          return (
            <div key={r.name} className="contents">
              <span className="max-w-28 truncate text-right sm:max-w-none" title={r.name}>{r.name}</span>
              <svg height={ROW} className="block w-full" role="img" aria-label={`${r.name}: ${r.text[m.name]}`}>
                <line x1="2%" x2="98%" y1={ROW / 2} y2={ROW / 2} stroke="var(--line)" />
                {base != null && <line x1={x(base)} x2={x(base)} y1={0} y2={ROW} stroke="var(--muted)" strokeDasharray="3 3" />}
                {s.low != null && s.high != null && <rect x={x(s.low)} width={`${Math.max(at(s.high) - at(s.low), 0.3)}%`} y={ROW / 2 - 6} height={12} rx={4} fill="var(--accent)" opacity={0.18}><title>{`${text(s.low)} – ${text(s.high)}`}</title></rect>}
                {used.map((j, i) => (
                  <circle key={j.id} cx={x(j.value!)} cy={ROW / 2 + stacked(used.slice(0, i).filter((o) => Math.abs(at(o.value!) - at(j.value!)) < 0.2).length)} r={4.5} fill="var(--accent)" stroke="var(--panel)" strokeWidth={2}><title>{`#${j.id}${j.seed != null ? ` · ${t("study.seed")} ${j.seed}` : ""}: ${text(j.value!)}`}</title></circle>
                ))}
                <line x1={x(s.mean)} x2={x(s.mean)} y1={6} y2={ROW - 6} stroke="var(--text)" strokeWidth={2}><title>{r.text[m.name]}</title></line>
              </svg>
            </div>
          );
        })}
        <span />
        <svg height={16} className="block w-full" aria-hidden="true">{ticks.map((v) => <text key={v} x={x(v)} y={12} textAnchor="middle" fontSize={11} fill="var(--muted)">{text(v)}</text>)}</svg>
      </div>
      <figcaption className="mt-1 text-xs text-muted">{t("study.strip_hint", { metric: `${m.name}${m.percent ? " (%)" : ""}` })}</figcaption>
    </figure>
  );
}
