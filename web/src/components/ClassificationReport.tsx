import clsx from "clsx";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { api, type ClassificationReport } from "../lib/api";
import { trackingLink } from "../lib/actions";
import { Modal } from "./Modal";
import { Card, Empty } from "./ui";

type Pred = ClassificationReport["predictions"][number];
export type SampleFilter = { kind: "cell"; true: number; pred: number } | { kind: "wrong" };

/** Samples of a filter: one confusion cell, or every misclassified image (most confident mistakes first). */
export function filterSamples(r: ClassificationReport, f: SampleFilter): Pred[] {
  const rows = f.kind === "cell" ? r.predictions.filter((p) => p.true === f.true && p.pred === f.pred) : r.predictions.filter((p) => p.true !== p.pred);
  return [...rows].sort((a, b) => b.score - a.score);
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** Confusion matrix (rows: true class, columns: predicted), per-class counts and the misclassified images. */
export function ClassificationReportView({ jobId, report }: { jobId: number; report: ClassificationReport }) {
  const { t } = useTranslation();
  const r = report;
  const names = r.classes.map((c) => c.name);
  const [filter, setFilter] = useState<SampleFilter>({ kind: "wrong" });
  const [open, setOpen] = useState<Pred | null>(null);
  const samples = useMemo(() => filterSamples(r, filter), [r, filter]);
  const maxCell = Math.max(1, ...r.confusion.flat());
  const wrong = r.predictions.filter((p) => p.true !== p.pred).length;
  const m = r.metrics;
  const action = r.task === "action"; // windows of tracks instead of images
  return (
    <>
      <Card title={t("exp.cls_title")} extra={<span className="text-xs text-muted">{t("exp.cls_best", { epoch: r.best_epoch ?? "—" })}</span>}>
        <dl className="m-0 grid grid-cols-2 gap-3 sm:grid-cols-4" data-testid="cls-metrics">
          {([["top1", m.top1, pct], ["macro_f1", m.macro_f1, pct], ["segment_top1", m.segment_top1, pct], ["top5", m.top5, pct], ["val_loss", m.val_loss, (v: number) => v.toFixed(4)]] as const)
            .filter(([, v]) => v != null).map(([k, v, f]) => (
              <div key={k} className="rounded-lg bg-inner p-3">
                <dt className="text-xs text-muted">{t(`exp.m_${k}`)}</dt>
                <dd className="num m-0 text-xl font-bold">{f(v as number)}</dd>
              </div>
            ))}
        </dl>
        <p className="mt-3 mb-0 text-xs text-muted">{t(action ? "act.best_rule" : "exp.cls_best_rule", { n: r.num_samples, segments: r.num_segments })}</p>
        {action && <p className="mt-1 mb-0 text-xs text-muted" data-testid="act-split">{r.train_groups != null ? t("act.split", { train: r.train_groups, val: r.val_groups }) : t("act.split_val", { val: r.val_groups })}{skipped(r) > 0 && ` ${t("act.skipped", { count: skipped(r) })}`}</p>}
      </Card>
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card title={t("exp.confusion")}>
          <p className="mt-0 mb-2 text-xs text-muted">{t(action ? "act.confusion_hint" : "exp.confusion_hint")}</p>
          <div className="overflow-x-auto">
            <table className="border-collapse text-xs" aria-label={t("exp.confusion")}>
              <thead>
                <tr>
                  <th className="p-1 text-left text-muted">{t("exp.true_pred")}</th>
                  {names.map((n) => <th key={n} scope="col" className="max-w-20 truncate p-1 font-semibold" title={n}>{n}</th>)}
                </tr>
              </thead>
              <tbody>
                {r.confusion.map((row, i) => (
                  <tr key={i}>
                    <th scope="row" className="max-w-28 truncate p-1 text-left font-semibold" title={names[i]}>{names[i]}</th>
                    {row.map((n, j) => {
                      const active = filter.kind === "cell" && filter.true === i && filter.pred === j;
                      const alpha = n ? 0.15 + 0.85 * (n / maxCell) : 0;
                      return (
                        <td key={j} className="p-0.5">
                          <button type="button" disabled={!n} onClick={() => setFilter({ kind: "cell", true: i, pred: j })}
                            aria-label={t("exp.cell_label", { true: names[i], pred: names[j], n })} aria-pressed={active}
                            className={clsx("num h-9 w-12 rounded text-xs disabled:cursor-default", active && "ring-2 ring-accent", i === j && n ? "text-accent-ink" : "text-text")}
                            style={{ background: n ? (i === j ? `rgba(79,209,197,${alpha})` : `rgba(240,120,110,${alpha})`) : "var(--inner)" }}>
                            {n}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title={t("exp.per_class")}>
          <table className="w-full text-sm" aria-label={t("exp.per_class")}>
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="py-1 font-normal">{t("exp.class")}</th>
                {r.train_counts && <th className="py-1 text-right font-normal">{t(action ? "act.n_train" : "exp.n_train")}</th>}
                <th className="py-1 text-right font-normal">{t(action ? "act.n_val" : "exp.n_val")}</th>
                <th className="py-1 text-right font-normal">{t("exp.precision")}</th>
                <th className="py-1 text-right font-normal">{t("exp.recall")}</th>
                <th className="py-1 text-right font-normal">F1</th>
              </tr>
            </thead>
            <tbody>
              {r.per_class.map((c) => (
                <tr key={c.index} className="border-t border-line">
                  <td className="py-1.5">{c.name}</td>
                  {r.train_counts && <td className="num py-1.5 text-right">{r.train_counts[c.index] ?? 0}{action && r.train_segments && ` / ${r.train_segments[c.index]}`}</td>}
                  <td className="num py-1.5 text-right">{c.support}{action && r.val_segments && ` / ${r.val_segments[c.index]}`}</td>
                  <td className="num py-1.5 text-right">{pct(c.precision)}</td>
                  <td className="num py-1.5 text-right">{pct(c.recall)}</td>
                  <td className="num py-1.5 text-right">{pct(c.f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
      <Card title={filter.kind === "cell" ? t("exp.samples_cell", { true: names[filter.true], pred: names[filter.pred] }) : t(action ? "act.misclassified" : "exp.misclassified", { count: wrong })}
        extra={filter.kind === "cell" ? <button type="button" className="text-accent hover:underline" onClick={() => setFilter({ kind: "wrong" })}>{t("exp.show_misclassified")}</button> : undefined}>
        {!samples.length && <Empty>{t(action ? "act.no_misclassified" : "exp.no_misclassified")}</Empty>}
        {action ? <WindowTable rows={samples.slice(0, 120)} names={names} /> : <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(120px,1fr))] gap-2 p-0" aria-label={t("exp.samples")}>
          {samples.slice(0, 120).map((p) => (
            <li key={p.index}>
              <button type="button" onClick={() => setOpen(p)} className="w-full overflow-hidden rounded-lg border border-line bg-inner p-0 text-left hover:border-accent">
                <img src={api.sampleUrl(jobId, p.index)} alt={p.file?.split(/[\\/]/).pop() ?? ""} loading="lazy" className="aspect-square w-full object-cover" />
                <div className="px-1.5 py-1 text-[11px] leading-tight">
                  <div className="truncate">{t("exp.truth")}: <b>{names[p.true]}</b></div>
                  <div className={clsx("truncate", p.true !== p.pred && "text-red")}>{t("exp.pred")}: <b>{names[p.pred]}</b> {pct(p.score)}</div>
                </div>
              </button>
            </li>
          ))}
        </ul>}
        {samples.length > 120 && <p className="mb-0 text-xs text-muted">{t("exp.more_samples", { count: samples.length - 120 })}</p>}
      </Card>
      <Modal open={open != null} onOpenChange={(o) => !o && setOpen(null)} title={open?.file?.split(/[\\/]/).pop() ?? t("exp.sample")} wide>
        {open && (
          <div className="flex flex-col gap-3 sm:flex-row" data-testid="sample-detail">
            <img src={api.sampleUrl(jobId, open.index)} alt="" className="max-h-[60vh] min-w-0 rounded-lg bg-inner object-contain sm:w-2/3" style={{ imageRendering: "pixelated" }} />
            <dl className="m-0 flex flex-col gap-2 text-sm">
              <div><dt className="text-xs text-muted">{t("exp.truth")}</dt><dd className="m-0 font-bold">{names[open.true]} <span className="num font-normal text-muted">{pct(open.true_score)}</span></dd></div>
              <div><dt className="text-xs text-muted">{t("exp.pred")}</dt><dd className={clsx("m-0 font-bold", open.true !== open.pred && "text-red")}>{names[open.pred]} <span className="num font-normal text-muted">{pct(open.score)}</span></dd></div>
              <div><dt className="text-xs text-muted">{t("exp.top_classes")}</dt>
                <dd className="m-0"><ol className="m-0 pl-4">{open.top.map(([i, s]) => <li key={i}>{names[i]} <span className="num text-muted">{pct(s)}</span></li>)}</ol></dd></div>
              {open.file && <div><dt className="text-xs text-muted">{t("exp.file")}</dt><dd className="m-0 text-xs break-all">{open.file}</dd></div>}
            </dl>
          </div>
        )}
      </Modal>
    </>
  );
}

const skipped = (r: ClassificationReport) => Object.values({ ...r.val_skipped }).reduce((a, b) => a + b, 0) + Object.values({ ...r.train_skipped }).reduce((a, b) => a + b, 0);

/** Windows of an action model, each with a link to its video, track and frames. */
function WindowTable({ rows, names }: { rows: Pred[]; names: string[] }) {
  const { t } = useTranslation();
  if (!rows.length) return null;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-sm" aria-label={t("exp.samples")} data-testid="act-windows">
        <thead><tr className="text-left text-xs text-muted">{[t("act.video"), t("act.track"), t("trk.frame"), t("act.time"), t("exp.truth"), t("exp.pred"), ""].map((h, i) => <th key={i} className="px-1.5 py-1 font-medium">{h}</th>)}</tr></thead>
        <tbody>{rows.map((p) => (
          <tr key={p.index} className="border-t border-line">
            <td className="px-1.5 py-1.5">{p.sequence}</td><td className="num px-1.5">#{p.track_id}</td>
            <td className="num px-1.5">{p.start_frame}–{p.end_frame}</td><td className="num px-1.5">{p.start_time?.toFixed(2)}–{p.end_time?.toFixed(2)} s</td>
            <td className="px-1.5">{names[p.true]}</td><td className={clsx("px-1.5", p.true !== p.pred && "text-red")}>{names[p.pred]} <span className="num text-muted">{pct(p.score)}</span></td>
            <td className="px-1.5 text-right">{p.job != null && p.sequence != null ? <Link to={trackingLink(p.job, { sequence: p.sequence, track: p.track_id, start: p.start_frame, end: p.end_frame })}>{t("act.see")} →</Link> : <span className="text-xs text-muted" title={p.file}>{t("act.no_job")}</span>}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}
