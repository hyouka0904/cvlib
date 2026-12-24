import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router-dom";

import { SeedStrip } from "../components/SeedStrip";
import { Button, Card, ErrorBox, Loading, PageHeader, StatusBadge, Tag } from "../components/ui";
import { api, type StudyMetric, type StudyRow, type StudyTest } from "../lib/api";
import { fmtParams } from "../lib/format";

const cell = "border-b border-line px-2.5 py-2.5";
const linkCls = "inline-flex h-9 items-center rounded-lg border border-line2 px-3 text-sm no-underline";
const TONE: Record<string, "accent" | "red" | "gold" | "muted"> = { better: "accent", worse: "red", stopped: "gold" };
const SHOWN = 5;

const partName = (p: string) => p.replace(/^(node|loss|aug):/, "");
const signed = (v: number | null, m: StudyMetric) => (v == null ? "" : `${v >= 0 ? "+" : "−"}${Math.abs(v * (m.percent ? 100 : 1)).toFixed(m.digits)}`);

function Verdict({ test, metric, scale = true }: { test: StudyTest | null; metric: StudyMetric; scale?: boolean }) {
  const { t } = useTranslation();
  if (!test) return <span className="text-muted">—</span>;
  const m = scale ? metric : { ...metric, percent: false, digits: 3 };
  return (
    <span className="flex flex-col items-start gap-1">
      <span className="num whitespace-nowrap">{signed(test.mean, m)}{test.low != null && <span className="text-xs text-muted"> [{signed(test.low, m)}, {signed(test.high, m)}]</span>}</span>
      <span title={test.p != null ? t("study.p", { p: test.p < 0.001 ? "< 0.001" : test.p.toFixed(3) }) : undefined}><Tag tone={TONE[test.verdict] ?? "muted"}>{test.text}</Tag></span>
    </span>
  );
}

function PartCell({ value }: { value: unknown }) {
  const { t } = useTranslation();
  if (value === true) return <span aria-label={t("study.has")}>✓</span>;
  if (value === false) return <span className="text-red" aria-label={t("study.lacks")}>✗</span>;
  return <span className="num break-words">{value == null ? "" : typeof value === "string" ? value : JSON.stringify(value)}</span>;
}

function Trainings({ row }: { row: StudyRow }) {
  const { t } = useTranslation();
  return (
    <tr>
      <th scope="row" className={`${cell} text-left align-top font-medium`}>{row.name}</th>
      <td className={cell}>
        <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
          {row.jobs.map((j) => (
            <li key={j.id} className="flex flex-wrap items-center gap-2">
              <Link to={`/experiments/${j.id}`}>#{j.id}</Link>{j.seed != null && <span className="text-muted">{t("study.seed")} {j.seed}</span>}
              <StatusBadge status={j.status} />{j.progress != null && <span className="num text-xs text-muted">{Math.round(j.progress * 100)}%</span>}
              {j.stop_reason && <span className="text-xs text-gold">{t("study.stopped", { why: j.stop_reason })}</span>}
              {j.error && <span className="break-words text-xs text-red">{j.error}</span>}
            </li>
          ))}
        </ul>
      </td>
    </tr>
  );
}

export function Study() {
  const { t, i18n } = useTranslation();
  const id = Number(useParams().id);
  const lang = i18n.language.startsWith("zh") ? "zh-TW" : "en";
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["study", id, lang], queryFn: () => api.study(id, lang), refetchInterval: (s) => (s.state.data?.finished ? false : 5000) });
  const [chosen, setChosen] = useState<string[] | null>(null);
  const cancel = useMutation({ mutationFn: () => api.cancelStudy(id), onSuccess: () => { void qc.invalidateQueries({ queryKey: ["study", id] }); void qc.invalidateQueries({ queryKey: ["jobs"] }); } });
  if (q.isLoading) return <Loading />;
  if (q.error || !q.data) return <ErrorBox error={q.error ?? "not found"} onRetry={() => q.refetch()} />;
  const s = q.data;
  const names = chosen?.filter((n) => s.metrics.some((m) => m.name === n)) ?? s.metrics.slice(0, SHOWN).map((m) => m.name);
  const columns = s.metrics.filter((m) => names.includes(m.name));
  const main = s.metrics[0];
  const jobs = s.rows.flatMap((r) => r.jobs);
  const tests = s.rows.some((r) => r.seeds_test), samples = s.rows.some((r) => r.samples_test), sizes = s.rows.some((r) => r.params != null);
  const head = "border-b border-line px-2.5 py-2 text-left text-xs font-medium text-muted";
  return (
    <>
      <PageHeader title={s.name} subtitle={t("study.subtitle", { recipe: s.recipe, rows: s.rows.length, done: jobs.filter((j) => j.used).length, total: jobs.length })}>
        <Link to={`/compare?jobs=${jobs.slice(0, 50).map((j) => j.id).join(",")}`} className={linkCls}>{t("study.curves")}</Link>
        {!s.finished && <Button variant="danger" disabled={cancel.isPending} onClick={() => window.confirm(t("study.cancel_sure")) && cancel.mutate()}>{t("study.cancel")}</Button>}
      </PageHeader>
      {cancel.error && <ErrorBox error={cancel.error} />}
      <Card title={t("study.table")} extra={
        <span className="flex flex-wrap items-center gap-2">
          {columns.length > 0 && (["tex", "md", "csv"] as const).map((f) => <a key={f} href={api.studyExportUrl(id, f, lang, names)} download className={linkCls}>{t(`study.export_${f}`)}</a>)}
        </span>}>
        {s.metrics.length > 1 && (
          <div role="group" aria-label={t("study.columns")} className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-sm">
            {s.metrics.map((m) => (
              <label key={m.name} className="flex items-center gap-1.5"><input type="checkbox" className="h-4 w-4 accent-[var(--accent)]" checked={names.includes(m.name)} disabled={names.length === 1 && names[0] === m.name}
                onChange={(e) => setChosen(e.target.checked ? [...names, m.name] : names.filter((n) => n !== m.name))} />{m.name}</label>
            ))}
          </div>)}
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm" data-testid="study-table">
            <thead><tr>
              <th scope="col" className={head}>{t("study.variant")}</th>
              {s.parts.map((p) => <th key={p.part} scope="col" className={head} title={p.part}>{partName(p.part)}</th>)}
              {columns.map((m) => <th key={m.name} scope="col" className={head}>{m.name}{m.percent && " (%)"} {m.better === "lower" ? "↓" : "↑"}</th>)}
              <th scope="col" className={head}>{t("study.counted")}</th>
              {sizes && <th scope="col" className={head}>{t("cmp.params")}</th>}
              {tests && <th scope="col" className={head}>{t("study.over_seeds", { metric: s.metric })}</th>}
              {samples && s.samples && <th scope="col" className={head}>{t("study.over_samples", { metric: s.samples.name, n: s.samples.n })}</th>}
            </tr></thead>
            <tbody>
              {s.rows.map((r, i) => (
                <tr key={r.name}>
                  <th scope="row" className={`${cell} text-left font-medium`}>{r.name} {r.baseline && s.rows.length > 1 && <Tag>{t("study.reference")}</Tag>}</th>
                  {s.parts.map((p) => <td key={p.part} className={cell}><PartCell value={p.cells[i]} /></td>)}
                  {columns.map((m) => <td key={m.name} className={`${cell} num whitespace-nowrap ${r.rank[m.name] === 1 ? "font-bold" : r.rank[m.name] === 2 ? "underline underline-offset-4" : ""}`}>{r.text[m.name] || "—"}</td>)}
                  <td className={`${cell} num ${r.used < r.total ? "text-gold" : ""}`}>{r.used}/{r.total}</td>
                  {sizes && <td className={`${cell} num`}>{fmtParams(r.params)}</td>}
                  {tests && <td className={cell}>{r.baseline ? "" : <Verdict test={r.seeds_test} metric={main} />}</td>}
                  {samples && s.samples && <td className={cell}>{r.baseline ? "" : <Verdict test={r.samples_test} metric={main} scale={s.samples.name === s.metric} />}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {s.notes.map((n) => <p key={n} className="mt-2 mb-0 text-xs text-muted">{n}</p>)}
        {samples && <p className="mt-2 mb-0 text-xs text-muted">{t("study.samples_note")}</p>}
        {s.stop && <p className="mt-2 mb-0 text-xs text-muted">{t("study.rule", { after: Math.round(s.stop.after * 100), margin: Math.round(s.stop.margin * 100), others: s.stop.others })}</p>}
      </Card>
      {main && <Card title={t("study.strip", { metric: main.name })}>{s.rows.some((r) => r.used) ? <SeedStrip table={s} /> : <p className="m-0 text-sm text-muted">{t("study.waiting")}</p>}</Card>}
      <Card title={t("study.trainings")}>
        <div className="overflow-x-auto"><table className="w-full border-collapse text-sm"><tbody>{s.rows.map((r) => <Trainings key={r.name} row={r} />)}</tbody></table></div>
      </Card>
    </>
  );
}
