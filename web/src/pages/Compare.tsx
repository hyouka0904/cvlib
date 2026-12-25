import { useQueries, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useSearchParams } from "react-router-dom";

import { AnalyzeButton } from "../components/AnalyzeDialog";
import { BenchmarkBoard } from "../components/Benchmark";
import { LineChartView, type Series } from "../components/Chart";
import { CompareReport } from "../components/CompareReport";
import { markCompared } from "../components/FirstSteps";
import { ExternalCard } from "../components/ExternalModels";
import { SampleChanges } from "../components/SampleChanges";
import { Card, Empty, Loading, PageHeader, compactCls } from "../components/ui";
import { api, UNFINISHED } from "../lib/api";
import { HIDDEN_METRICS, loadAll, seriesOf } from "../lib/useJobMetrics";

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
  const chosen = metric || ["AP", "mIoU", "top1"].find((n) => names.includes(n)) || names.find((n) => n.includes("loss")) || names[0] || "";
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
  const [params, setParams] = useSearchParams();
  const ids = (params.get("jobs") ?? "").split(",").map(Number).filter((n) => Number.isInteger(n) && n > 0);
  const papers = (params.get("papers") ?? "").split(",").filter(Boolean);
  useEffect(() => { if (ids.length) markCompared(); }, [ids.length]);
  const jobs = useQueries({ queries: ids.map((id) => ({ queryKey: ["job", id], queryFn: () => api.job(id) })) }).flatMap((q) => (q.data ? [q.data] : []));
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: ids.length > 0 });
  const task = recipes.data?.find((r) => r.id === jobs[0]?.recipe_id)?.task ?? undefined;
  const done = jobs.filter((j) => j.status === "done");
  const measured = done.filter((j) => ["train", "eval", "external"].includes(j.kind));
  const models = done.filter((j) => ["train", "eval"].includes(j.kind));
  const setPapers = (names: string[]) => setParams((p) => {
    if (names.length) p.set("papers", names.join(","));
    else p.delete("papers");
    return p;
  }, { replace: true });
  return (
    <>
      <PageHeader title={t("cmp.title")} subtitle={t("cmp.hint")}>{models.length > 0 && <AnalyzeButton jobs={models} />}</PageHeader>
      {(ids.length > 0 || papers.length > 0) && <CompareReport jobs={ids} papers={papers} onPapers={setPapers} />}
      {measured.length > 1 && <SampleChanges key={measured.map((j) => j.id).join()} jobs={measured} />}
      {ids.length > 0 ? <RunCompare ids={ids} /> : <Card title={t("cmp.runs")}><Empty><Link to="/experiments">{t("cmp.none_selected")}</Link></Empty></Card>}
      <Card title={t("cmp.board")} extra={<span className="text-xs text-muted">{t("overview.bench_hint")}</span>}><BenchmarkBoard start={task} /></Card>
      <ExternalCard />
    </>
  );
}
