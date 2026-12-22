import clsx from "clsx";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { api, type SegmentationReport, type SegSampleKind } from "../lib/api";
import { Modal } from "./Modal";
import { Card, Empty } from "./ui";

type Sample = SegmentationReport["samples"][number];
export type SampleOrder = "worst" | "errors" | "name";

/** Validation images to look at first: lowest image mIoU (or most wrong pixels), then by name. */
export function sortSamples(samples: Sample[], order: SampleOrder): Sample[] {
  const s = [...samples];
  if (order === "worst") s.sort((a, b) => a.mIoU - b.mIoU || b.errors - a.errors);
  else if (order === "errors") s.sort((a, b) => b.errors - a.errors || a.mIoU - b.mIoU);
  else s.sort((a, b) => String(a.file ?? a.index).localeCompare(String(b.file ?? b.index)));
  return s;
}

/** Classes left out of mIoU: absent from the ground truth and never predicted (their IoU is undefined). */
export function absentClasses(r: SegmentationReport): string[] {
  return r.per_class.filter((c) => c.iou == null).map((c) => c.name);
}

const pct = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const VIEWS: SegSampleKind[] = ["image", "gt", "pred", "error"];

/** mIoU, pixel accuracy and per-class IoU of a semantic segmentation run, and its validation images with their
 * ground truth, prediction and error pixels. */
export function SegmentationReportView({ jobId, report }: { jobId: number; report: SegmentationReport }) {
  const { t } = useTranslation();
  const r = report;
  const m = r.metrics;
  const [order, setOrder] = useState<SampleOrder>("worst");
  const [open, setOpen] = useState<Sample | null>(null);
  const samples = useMemo(() => sortSamples(r.samples, order), [r.samples, order]);
  const absent = absentClasses(r);
  const predictedOnly = r.per_class.filter((c) => c.iou === 0 && !c.gt_pixels && c.pred_pixels).map((c) => c.name);
  const metrics: [string, number | undefined, (v: number) => string][] = [
    ["mIoU", m.mIoU, pct], ["pixel_acc", m.pixel_acc, pct], ["mean_acc", m.mean_acc, pct], ["val_loss", m.val_loss, (v) => v.toFixed(4)],
  ];
  return (
    <>
      <Card title={t("exp.seg_title")} extra={<span className="text-xs text-muted">{t("exp.seg_best", { epoch: r.best_epoch ?? "—", epoch_now: r.epoch ?? "—" })}</span>}>
        <dl className="m-0 grid grid-cols-2 gap-3 sm:grid-cols-4" data-testid="seg-metrics">
          {metrics.filter(([, v]) => v != null).map(([k, v, f]) => (
            <div key={k} className="rounded-lg bg-inner p-3">
              <dt className="text-xs text-muted">{t(`exp.m_${k}`)}</dt>
              <dd className="num m-0 text-xl font-bold" data-testid={`seg-${k}`}>{f(v as number)}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 mb-0 text-xs text-muted">{t("exp.seg_rule", { n: r.num_samples })}</p>
      </Card>
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card title={t("exp.seg_per_class")}>
          <table className="w-full border-collapse text-sm" aria-label={t("exp.seg_per_class")} data-testid="seg-per-class">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="py-1 font-normal">{t("exp.class")}</th>
                <th className="py-1 font-normal">IoU</th>
                <th className="py-1 text-right font-normal">{t("exp.m_acc")}</th>
                <th className="py-1 text-right font-normal">{t("exp.seg_gt_px")}</th>
                <th className="py-1 text-right font-normal">{t("exp.seg_pred_px")}</th>
              </tr>
            </thead>
            <tbody>
              {r.per_class.map((c) => (
                <tr key={c.id} className="border-t border-line">
                  <td className="py-1.5"><span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: c.color }} />{c.name}<span className="text-xs text-muted">#{c.id}</span></span></td>
                  <td className="w-40 py-1.5">
                    {c.iou == null ? <span className="text-xs text-muted" title={t("exp.seg_absent_hint")}>{t("exp.seg_absent")}</span> : (
                      <span className="flex items-center gap-2">
                        <span className="h-1.5 flex-1 overflow-hidden rounded bg-line"><span className="block h-full bg-accent" style={{ width: `${c.iou * 100}%` }} /></span>
                        <span className="num w-12 text-right text-xs">{pct(c.iou)}</span>
                      </span>
                    )}
                  </td>
                  <td className="num py-1.5 text-right text-xs">{pct(c.acc)}</td>
                  <td className="num py-1.5 text-right text-xs text-muted">{c.gt_pixels.toLocaleString()}</td>
                  <td className="num py-1.5 text-right text-xs text-muted">{c.pred_pixels.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-3 flex flex-col gap-1.5 text-xs text-muted" data-testid="seg-miou-rule">
            <p className="m-0">{t("exp.seg_miou_rule")}</p>
            {absent.length > 0 && <p className="m-0 text-gold">{t("exp.seg_absent_list", { names: absent.join(", ") })}</p>}
            {predictedOnly.length > 0 && <p className="m-0 text-gold">{t("exp.seg_predicted_only", { names: predictedOnly.join(", ") })}</p>}
          </div>
        </Card>
        <Card title={t("exp.seg_samples")} extra={
          <select value={order} onChange={(e) => setOrder(e.target.value as SampleOrder)} aria-label={t("exp.seg_order")} className="h-8 rounded-lg border border-line2 bg-inner px-2 text-xs">
            {(["worst", "errors", "name"] as const).map((o) => <option key={o} value={o}>{t(`exp.seg_order_${o}`)}</option>)}
          </select>
        }>
          <p className="mt-0 mb-2 text-xs text-muted">{t("exp.seg_samples_hint")}</p>
          {!samples.length ? <Empty>{t("exp.seg_no_samples")}</Empty> : (
            <ul className="m-0 grid max-h-[420px] list-none grid-cols-3 gap-2 overflow-y-auto p-0 sm:grid-cols-4" data-testid="seg-samples">
              {samples.map((s) => (
                <li key={s.index}>
                  <button type="button" onClick={() => setOpen(s)} title={s.file} className="group relative block aspect-square w-full overflow-hidden rounded-md border border-line bg-inner p-0">
                    <img src={api.segSampleUrl(jobId, s.index, s.pred_file ? "error" : "image")} alt={s.file?.split(/[\\/]/).pop() ?? `#${s.index}`} loading="lazy" className="h-full w-full object-contain" />
                    <span className="absolute inset-x-0 bottom-0 flex bg-black/70 px-1 py-0.5 text-[10px] text-white">
                      <span className="truncate">{s.file?.split(/[\\/]/).pop()}</span>
                      <span className="num ml-auto">{pct(s.mIoU)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <SampleModal jobId={jobId} report={r} sample={open} onClose={() => setOpen(null)} />
    </>
  );
}

function SampleModal({ jobId, report, sample, onClose }: { jobId: number; report: SegmentationReport; sample: Sample | null; onClose: () => void }) {
  const { t } = useTranslation();
  const [solo, setSolo] = useState<SegSampleKind | null>(null);
  if (!sample) return null;
  const views = sample.pred_file ? VIEWS : (["image", "gt"] as SegSampleKind[]);
  return (
    <Modal open onOpenChange={(o) => { if (!o) { setSolo(null); onClose(); } }} title={sample.file?.split(/[\\/]/).pop() ?? `#${sample.index}`} wide>
      <div className="flex flex-col gap-3" data-testid="seg-sample">
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
          <span>mIoU <b className="num">{pct(sample.mIoU)}</b></span>
          <span>{t("exp.m_pixel_acc")} <b className="num">{pct(sample.pixel_acc)}</b></span>
          <span className="text-muted">{t("exp.seg_wrong_px", { errors: sample.errors.toLocaleString(), labelled: sample.labelled.toLocaleString() })}</span>
          <span className="text-muted">{sample.width}×{sample.height}</span>
        </div>
        {!sample.pred_file && <p className="m-0 text-xs text-gold">{t("exp.seg_no_pred")}</p>}
        <div className={clsx("grid gap-2", solo ? "grid-cols-1" : "grid-cols-2")}>
          {(solo ? [solo] : views).map((k) => (
            <figure key={k} className="m-0">
              <button type="button" onClick={() => setSolo(solo ? null : k)} className="block w-full rounded-md border border-line bg-inner p-0" title={t("exp.seg_zoom")}>
                <img src={api.segSampleUrl(jobId, sample.index, k)} alt={t(`exp.seg_view_${k}`)} className={clsx("mx-auto block h-auto w-auto max-w-full [image-rendering:pixelated]", solo ? "max-h-[70vh]" : "max-h-[32vh]")} data-testid={`seg-view-${k}`} />
              </button>
              <figcaption className="mt-1 text-xs text-muted">{t(`exp.seg_view_${k}`)}</figcaption>
            </figure>
          ))}
        </div>
        <ul className="m-0 flex list-none flex-wrap gap-3 p-0 text-xs">
          {report.classes.map((c) => <li key={c.id} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: c.color }} />{c.name}</li>)}
          <li className="flex items-center gap-1.5 text-muted"><span className="h-2.5 w-2.5 rounded-sm bg-black" />{t("mask.unlabelled")}</li>
          <li className="flex items-center gap-1.5 text-muted"><span className="h-2.5 w-2.5 rounded-sm bg-[#ff0000]" />{t("exp.seg_error_px")}</li>
        </ul>
      </div>
    </Modal>
  );
}
