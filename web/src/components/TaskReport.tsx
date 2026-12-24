import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { api, type ReportTable, type TaskReport } from "../lib/api";
import { Modal } from "./Modal";
import { is3d, viewerUrl } from "../lib/scenes";
import { Card, Empty, WarningList } from "./ui";

/** A report number: percentages with one decimal, small numbers with enough digits to tell two runs apart. */
export function fmtMetric(v: number | null | undefined, percent: boolean): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (percent) return `${(v * 100).toFixed(1)}%`;
  if (Number.isInteger(v) && Math.abs(v) >= 1) return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(4);
}

const cell = (v: ReportTable["rows"][number][number]) => (v == null ? "—" : typeof v !== "number" ? v : Number.isInteger(v) ? String(v) : v.toFixed(3));

export function TableCard({ table }: { table: ReportTable }) {
  const { t } = useTranslation();
  const title = t(`report.${table.title}`, { defaultValue: table.title });
  return (
    <Card title={title}>
      {table.rows.length === 0 ? <Empty>{t("common.none")}</Empty> : (
        <div className="max-h-96 overflow-auto">
          <table className="w-full border-collapse text-sm" aria-label={title}>
            <thead><tr className="text-left text-xs text-muted">{table.columns.map((c, i) => <th key={c} className={`border-b border-line px-2 py-2 font-medium whitespace-nowrap ${i ? "text-right" : ""}`}>{t(`report.col_${c}`, { defaultValue: c })}</th>)}</tr></thead>
            <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className={`border-b border-line px-2 py-1.5 ${j ? "num text-right" : ""}`}>{cell(v)}</td>)}</tr>)}</tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

/** The evaluation report of any task without a page of its own: its metrics, its tables and its worst samples. */
export function TaskReportView({ jobId, report }: { jobId: number; report: TaskReport }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState<number | null>(null);
  const shown = open == null ? null : report.samples[open];
  // the pictures are written again after every evaluation under the same names
  const url = (image: string) => `${api.fileUrl(jobId, image)}?epoch=${report.epoch ?? 0}`;
  return (
    <>
      <Card title={t("report.title", { task: t(`task.${report.task}`, { defaultValue: report.task }) })}
        extra={report.epoch != null ? <span className="text-xs text-muted">{t("exp.seg_best", { epoch: report.best_epoch ?? "—", epoch_now: report.epoch })}</span> : undefined}>
        <dl className="m-0 grid grid-cols-2 gap-3 sm:grid-cols-4" data-testid="report-metrics">
          {Object.entries(report.metrics).map(([k, v]) => {
            const info = report.metric_info[k];
            return (
              <div key={k} className="rounded-lg bg-inner p-3">
                <dt className="text-xs text-muted">{k}{info?.better === "lower" ? " ↓" : ""}{k === report.best_metric ? " ★" : ""}</dt>
                <dd className="num m-0 text-xl font-bold" data-testid={`report-${k}`}>{fmtMetric(v, info?.percent ?? false)}</dd>
              </div>
            );
          })}
        </dl>
        <p className="mt-3 mb-0 text-xs text-muted">{t(report.protocol ? "report.rule_measured" : report.num_samples ? "report.rule" : "report.rule_own", { n: report.num_samples, metric: report.best_metric, how: report.protocol })}</p>
        <WarningList items={report.warnings} />
      </Card>
      {report.tables.length > 0 && <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">{report.tables.map((x) => <TableCard key={x.title} table={x} />)}</div>}
      {report.samples.length > 0 && (
        <Card title={t(report.task === "own" ? "report.pictures" : "report.samples")}>
          <ul className="m-0 grid list-none grid-cols-2 gap-3 p-0 sm:grid-cols-3 xl:grid-cols-4" aria-label={t(report.task === "own" ? "report.pictures" : "report.samples")}>
            {report.samples.map((s, i) => (
              <li key={i} className="min-w-0">
                <button type="button" onClick={() => setOpen(i)} className="block w-full rounded-lg border border-line bg-inner p-1 text-left hover:border-accent-line">
                  {s.image && <img src={url(s.image)} alt={s.name} loading="lazy" className="block h-36 w-full object-contain" />}
                  <span className="block truncate px-1 pt-1 text-xs">{s.name} {s.score != null && <span className="num text-muted">{s.score.toFixed(3)}</span>}</span>
                  {s.note && <span className="block truncate px-1 text-xs text-muted">{s.note}</span>}
                </button>
              </li>
            ))}
          </ul>
        </Card>
      )}
      {(report.files?.length ?? 0) > 0 && (
        <Card title={t("report.files")}>
          <ul className="m-0 flex list-none flex-col gap-1 p-0 text-sm" aria-label={t("report.files")}>
            {report.files!.map((f) => <li key={f.name}>{f.file ? <a href={url(f.file)} download={f.name}>{f.name}</a> : f.name}{f.bytes != null && <span className="num ml-2 text-xs text-muted">{f.bytes >= 1e6 ? `${(f.bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(f.bytes / 1e3))} KB`}</span>}{f.file && is3d(f.file) && <Link className="ml-2" to={viewerUrl({ job: jobId, file: f.file })}>{t("three.view")}</Link>}</li>)}
          </ul>
        </Card>
      )}
      {shown && (
        <Modal open onOpenChange={(o) => { if (!o) setOpen(null); }} title={shown.name} wide>
          {shown.image && <img src={url(shown.image)} alt={shown.name} className="block max-h-[70vh] w-full object-contain" />}
          <p className="mb-0 text-sm text-muted">{shown.note}</p>
        </Modal>
      )}
    </>
  );
}
