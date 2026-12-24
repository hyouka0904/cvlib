import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { analysisApi, type SampleRow } from "../lib/analysis";
import type { Job } from "../lib/api";
import { AnalyzeButton } from "./AnalyzeDialog";
import { Button, Card, Empty, ErrorBox, Loading, compactCls } from "./ui";

const SHOWN = 50;
const cell = "border-b border-line px-2.5 py-2";

/** Which samples got better or worse from one model to another. */
export function SampleChanges({ jobs }: { jobs: Job[] }) {
  const { t } = useTranslation();
  const [pair, setPair] = useState<[number, number]>([jobs[0].id, jobs[1].id]);
  const [a, b] = pair.every((id) => jobs.some((j) => j.id === id)) ? pair : [jobs[0].id, jobs[1].id];
  const [only, setOnly] = useState<"all" | "better" | "worse">("all");
  const [count, setCount] = useState(SHOWN);
  const [ticked, setTicked] = useState<string[]>([]);
  const q = useQuery({ queryKey: ["samples", a, b], queryFn: () => analysisApi.samples(a, b), enabled: a !== b, retry: false });
  const d = q.data;
  const rows = (d?.rows ?? []).filter((r) => only === "all" || (only === "better" ? r.change > 0 : r.change < 0));
  const top = Math.max(1e-9, ...(d?.rows ?? []).map((r) => Math.abs(r.change)));
  const chosen = [a, b].flatMap((id) => jobs.filter((j) => j.id === id)); // the first is what the other is compared with
  const select = (i: 0 | 1, label: string) => (
    <label className="flex items-center gap-2 text-sm text-muted">{label}
      <select className={`${compactCls} max-w-60`} value={[a, b][i]} onChange={(e) => { const n: [number, number] = [a, b]; n[i] = Number(e.target.value); setPair(n); setTicked([]); setCount(SHOWN); }}>{jobs.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}</select></label>);
  const bar = (r: SampleRow) => <span aria-hidden="true" className="relative block h-2.5 w-28 rounded bg-inner"><span className={`absolute h-full rounded ${r.change < 0 ? "bg-red" : "bg-accent"}`} style={{ width: `${(Math.abs(r.change) / top) * 50}%`, [r.change < 0 ? "right" : "left"]: "50%" }} /></span>;
  return (
    <Card title={t("smp.title")} extra={a !== b && d && <a href={analysisApi.samplesCsv(a, b)} download className="inline-flex h-9 items-center rounded-lg border border-line2 px-3 text-sm no-underline">CSV</a>}>
      <div className="mb-3 flex flex-wrap items-center gap-4">{select(0, t("smp.from"))}{select(1, t("smp.to"))}</div>
      {a === b ? <Empty>{t("smp.two")}</Empty> : q.error ? <ErrorBox error={q.error} /> : !d ? <Loading /> : (
        <>
          <p className="mb-3 mt-0 text-sm">{t("smp.summary", { better: d.better_count, worse: d.worse_count, same: d.same_count, metric: `${d.name} ${d.better === "lower" ? "↓" : "↑"}`, mean: `${d.mean > 0 ? "+" : ""}${d.mean.toFixed(4)}` })}</p>
          <div className="mb-2 flex flex-wrap items-center gap-3">
            <select aria-label={t("smp.show")} className={compactCls} value={only} onChange={(e) => { setOnly(e.target.value as typeof only); setCount(SHOWN); }}>{(["all", "better", "worse"] as const).map((k) => <option key={k} value={k}>{t(`smp.${k}`)}</option>)}</select>
            {rows.length > 0 && chosen.every((j) => j.kind !== "external") && <AnalyzeButton jobs={chosen} samples={ticked.length ? ticked : rows.slice(0, 12).map((r) => r.key)} label={ticked.length ? t("smp.draw_ticked", { n: ticked.length }) : t("smp.draw")} />}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-sm" data-testid="samples">
              <thead><tr className="text-left text-xs text-muted"><th className={cell}><span className="sr-only">{t("exp.select")}</span></th><th scope="col" className={cell}>{t("an.sample")}</th><th scope="col" className={cell}>{d.names[0]}</th><th scope="col" className={cell}>{d.names[1]}</th><th scope="col" colSpan={2} className={cell}>{t("smp.change")}</th></tr></thead>
              <tbody>{rows.slice(0, count).map((r) => (
                <tr key={r.key}>
                  <td className={cell}><input type="checkbox" aria-label={r.key} className="h-4 w-4 accent-[var(--accent)]" checked={ticked.includes(r.key)} onChange={(e) => setTicked(e.target.checked ? [...ticked, r.key] : ticked.filter((k) => k !== r.key))} /></td>
                  <td className={`${cell} break-all font-mono text-xs`}>{r.key}</td><td className={`${cell} num`}>{r.a.toFixed(4)}</td><td className={`${cell} num`}>{r.b.toFixed(4)}</td>
                  <td className={cell}>{bar(r)}</td><td className={`${cell} num`}>{r.change > 0 ? "+" : ""}{r.change.toFixed(4)}</td>
                </tr>))}</tbody>
            </table>
          </div>
          {rows.length > count && <div className="mt-3 flex justify-center"><Button onClick={() => setCount(count + 200)}>{t("exp.more")}</Button></div>}
          {d.total > d.rows.length && <p className="mb-0 mt-2 text-xs text-muted">{t("smp.cut", { n: d.rows.length, total: d.total })}</p>}
        </>)}
    </Card>
  );
}
