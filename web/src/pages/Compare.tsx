import { useQueries, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useSearchParams } from "react-router-dom";

import { LineChartView, type Series } from "../components/Chart";
import { Card, Empty, ErrorBox, Loading, PageHeader, Tag, compactCls } from "../components/ui";
import { api, UNFINISHED } from "../lib/api";
import { fmtParams } from "../lib/format";
import { HIDDEN_METRICS, loadAll, seriesOf } from "../lib/useJobMetrics";

function FullBoard() {
  const { t } = useTranslation();
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  if (board.isLoading) return <Loading />;
  if (board.error) return <ErrorBox error={board.error} />;
  const rows = board.data ?? [];
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[820px] border-separate border-spacing-0 text-sm">
        <thead>
          <tr className="text-left text-xs tracking-wider text-muted">
            {[t("overview.model_col"), t("cmp.published"), t("cmp.cvlib"), t("overview.params"), t("cmp.gflops"), t("cmp.latency"), t("cmp.input"), t("cmp.source")].map((h) => (
              <th key={h} scope="col" className="border-b border-line px-2.5 py-3 font-medium">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th scope="row" className="border-b border-line px-2.5 py-2.5 text-left font-medium">
                <div>{r.name}</div><div className="text-xs font-normal text-muted">{t(`family.${r.family}`)} · <Link to={`/experiments?new=${encodeURIComponent(r.recipe_id)}`}>{r.recipe}</Link></div>
              </th>
              <td className="num border-b border-line px-2.5 py-2.5">{r.ap.toFixed(1)}</td>
              <td className="border-b border-line px-2.5 py-2.5">{r.cvlib_ap == null ? <Tag>{t("overview.pending")}</Tag> : <Tag tone={r.verified ? "accent" : "red"}>{r.cvlib_ap.toFixed(1)}</Tag>}</td>
              <td className="num border-b border-line px-2.5 py-2.5">{fmtParams(r.params)}</td>
              <td className="num border-b border-line px-2.5 py-2.5">{r.gflops ?? "—"}</td>
              <td className="num border-b border-line px-2.5 py-2.5 text-muted">{r.speed?.latency_ms ? `${r.speed.latency_ms.toFixed(1)} ms` : "—"}</td>
              <td className="num border-b border-line px-2.5 py-2.5 text-muted">{r.input}</td>
              <td className="border-b border-line px-2.5 py-2.5 text-xs text-muted">{r.source}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RunCompare({ ids }: { ids: number[] }) {
  const { t } = useTranslation();
  const jobs = useQueries({ queries: ids.map((id) => ({ queryKey: ["job", id], queryFn: () => api.job(id) })) });
  const metrics = useQueries({ queries: ids.map((id, i) => ({
    queryKey: ["metrics-all", id], queryFn: () => loadAll(id, () => false), refetchInterval: UNFINISHED.includes(jobs[i].data?.status ?? "running") ? 15000 : false,
  })) });
  const names = useMemo(() => {
    const all = new Set<string>();
    metrics.forEach((m) => m.data?.points.forEach((p) => !HIDDEN_METRICS.has(p.name) && all.add(p.name)));
    return [...all].sort((a, b) => (a.startsWith("AP") ? -1 : 0) - (b.startsWith("AP") ? -1 : 0) || a.localeCompare(b));
  }, [metrics]);
  const [metric, setMetric] = useState<string>("");
  const chosen = metric || names.find((n) => n === "AP") || names.find((n) => n.includes("loss")) || names[0] || "";
  const series: Series[] = useMemo(
    () =>
      ids.flatMap((id, i) => {
        // one line per phase (train / val), the last value per step (a resumed run repeats steps)
        const own = seriesOf(metrics[i].data?.points ?? [], chosen);
        const base = `#${id} ${jobs[i].data?.name ?? ""}`.trim();
        return own.length ? own.map((s) => ({ ...s, name: own.length > 1 ? `${base} · ${s.name}` : base })) : [{ name: base, data: [] }];
      }),
    [ids, metrics, jobs, chosen],
  );
  if (metrics.some((m) => m.isLoading)) return <Loading />;
  return (
    <Card title={t("cmp.runs")} extra={
      <span className="flex items-center gap-2"><label htmlFor="cmp-metric" className="text-muted">{t("cmp.metric")}</label>
        <select id="cmp-metric" className={compactCls} value={chosen} onChange={(e) => setMetric(e.target.value)}>
          {names.map((n) => <option key={n} value={n}>{n}</option>)}
        </select></span>}>
      {names.length === 0 ? <Empty>{t("exp.no_metrics")}</Empty> : <LineChartView series={series} height={360} logY={chosen.includes("loss") && series.every((s) => s.data.every(([, v]) => v > 0))} />}
    </Card>
  );
}

export function Compare() {
  const { t } = useTranslation();
  const [params] = useSearchParams();
  const ids = (params.get("jobs") ?? "").split(",").map(Number).filter((n) => Number.isInteger(n) && n > 0);
  return (
    <>
      <PageHeader title={t("cmp.title")} subtitle={t("cmp.hint")} />
      {ids.length > 0 ? <RunCompare ids={ids} /> : <Card title={t("cmp.runs")}><Empty><Link to="/experiments">{t("cmp.none_selected")}</Link></Empty></Card>}
      <Card title={t("cmp.board")} extra={<span className="text-xs text-muted">{t("overview.bench_hint")}</span>}><FullBoard /></Card>
    </>
  );
}
