import clsx from "clsx";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { api, type KeypointReport, type KptSample } from "../lib/api";
import { kpColor } from "../lib/keypoints";
import { Modal } from "./Modal";
import { Bar, Card, Empty } from "./ui";

export type KptOrder = "worst" | "error" | "name";

/** Validation images to look at first: lowest PCK (misses first), largest mean error, or by name. */
export function sortKptSamples(samples: KptSample[], order: KptOrder): KptSample[] {
  const s = [...samples];
  const pck = (x: KptSample) => x.pck ?? 2;
  const err = (x: KptSample) => x.mean_error_px ?? -1;
  if (order === "worst") s.sort((a, b) => b.misses - a.misses || pck(a) - pck(b) || err(b) - err(a));
  else if (order === "error") s.sort((a, b) => err(b) - err(a) || pck(a) - pck(b));
  else s.sort((a, b) => String(a.file ?? a.index).localeCompare(String(b.file ?? b.index)));
  return s;
}

const pct = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const base = (f?: string) => (f ? f.split(/[\\/]/).pop() : undefined);

/** PCK overall and per keypoint (with the normaliser, threshold and box source spelled out), OKS AP when the
 * skeleton has sigmas, and a viewer drawing ground truth, prediction and per-point error on each image. */
export function KeypointReportView({ jobId, report }: { jobId: number; report: KeypointReport }) {
  const { t } = useTranslation();
  const r = report;
  const m = r.metrics;
  const thr = r.pck_rule.thr;
  const [order, setOrder] = useState<KptOrder>("worst");
  const [open, setOpen] = useState<KptSample | null>(null);
  const samples = useMemo(() => sortKptSamples(r.samples ?? [], order), [r.samples, order]);
  const tiles: [string, string, number | undefined, (v: number) => string][] = [
    ["PCK", `PCK@${thr}`, m.PCK, pct],
    ["PCK@0.05", "PCK@0.05", m["PCK@0.05"], pct],
    ["PCK@0.2", "PCK@0.2", m["PCK@0.2"], pct],
    ["PCK_visible", t("exp.kpt_pck_visible", { thr }), m.PCK_visible, pct],
    ["NME", "NME", m.NME, (v) => v.toFixed(4)],
    ["mean_error_px", t("exp.kpt_mean_error"), m.mean_error_px, (v) => `${v.toFixed(2)} px`],
    ["OKS_AP", "OKS AP", m.OKS_AP, pct],
    ["OKS_AP50", "OKS AP50", m.OKS_AP50, pct],
    ["val_loss", "val_loss", m.val_loss, (v) => v.toFixed(4)],
  ];
  return (
    <>
      <Card title={t("exp.kpt_title")} extra={<span className="text-xs text-muted">{t("exp.seg_best", { epoch: r.best_epoch ?? "—", epoch_now: r.epoch ?? "—" })}</span>}>
        <dl className="m-0 grid grid-cols-2 gap-3 sm:grid-cols-4" data-testid="kpt-metrics">
          {tiles.filter(([, , v]) => v != null).map(([k, label, v, f]) => (
            <div key={k} className="rounded-lg bg-inner p-3">
              <dt className="text-xs text-muted">{label}</dt>
              <dd className="num m-0 text-xl font-bold" data-testid={`kpt-m-${k}`}>{f(v as number)}</dd>
            </div>
          ))}
        </dl>
        <ul className="mt-3 mb-0 flex list-none flex-col gap-0.5 p-0 text-xs text-muted" data-testid="kpt-rule">
          <li>{t("exp.kpt_box_source", { source: t(`exp.kpt_source_${r.box_source === "detections" ? "detections" : "gt"}`) })}</li>
          <li>{t("exp.kpt_rule", { thr, norm: r.pck_rule.norm, counted: r.pck_rule.counted, n: r.num_instances, images: r.num_samples })}</li>
          <li>{t("exp.kpt_misses", { rule: r.pck_rule.misses })}</li>
          <li>{t("exp.kpt_best", { metric: r.best_metric, thr })}</li>
          <li>{r.oks ? t("exp.kpt_oks", { area: r.oks.area }) : t("exp.kpt_no_oks")}</li>
        </ul>
      </Card>
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card title={t("exp.kpt_per_keypoint")}>
          <table className="w-full border-collapse text-sm" data-testid="kpt-per-keypoint-report">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="py-1 font-normal">{t("exp.kpt_keypoint")}</th>
                <th className="py-1 font-normal">PCK@{thr}</th>
                <th className="py-1 text-right font-normal">{t("exp.kpt_err_px")}</th>
                <th className="py-1 text-right font-normal">{t("exp.kpt_counted")}</th>
                {r.oks && <th className="py-1 text-right font-normal">σ</th>}
              </tr>
            </thead>
            <tbody>
              {r.per_keypoint.map((p) => (
                <tr key={p.index} className="border-t border-line">
                  <td className="py-1"><span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: kpColor(p.index) }} />{p.index + 1}. {p.name}</td>
                  <td className="w-40 py-1"><div className="flex items-center gap-2"><span className="num w-12">{pct(p.PCK)}</span><div className="flex-1"><Bar value={p.PCK ?? 0} height={6} /></div></div></td>
                  <td className="num py-1 text-right">{p.mean_error_px == null ? "—" : p.mean_error_px.toFixed(1)}</td>
                  <td className="num py-1 text-right text-muted" title={t("exp.kpt_vis_occ", { v: p.visible, o: p.occluded })}>{p.counted}</td>
                  {r.oks && <td className="num py-1 text-right text-muted">{r.oks.sigmas[p.index]}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title={t("exp.kpt_images")} extra={
          <select value={order} onChange={(e) => setOrder(e.target.value as KptOrder)} aria-label={t("exp.seg_order")} className="h-8 rounded-lg border border-line2 bg-inner px-2 text-xs">
            {(["worst", "error", "name"] as const).map((o) => <option key={o} value={o}>{t(`exp.kpt_order_${o}`)}</option>)}
          </select>
        }>
          {!samples.length ? <Empty>{t("exp.seg_no_samples")}</Empty> : (
            <ul className="m-0 max-h-96 list-none overflow-y-auto p-0" data-testid="kpt-samples">
              {samples.map((s) => (
                <li key={s.index}>
                  <button type="button" onClick={() => setOpen(s)} className="flex h-9 w-full items-center gap-2 rounded-md px-2 text-left text-sm hover:bg-hover">
                    <span className="truncate">{base(s.file) ?? `#${s.index}`}</span>
                    <span className="text-xs text-muted">{t("exp.kpt_n_instances", { count: s.instances.length })}</span>
                    {s.misses > 0 && <span className="text-xs text-red">{t("exp.kpt_n_misses", { count: s.misses })}</span>}
                    <span className="num ml-auto text-xs">{pct(s.pck)}</span>
                    <span className="num w-16 text-right text-xs text-muted">{s.mean_error_px == null ? "—" : `${s.mean_error_px.toFixed(1)}px`}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      {open && <KptSampleModal jobId={jobId} report={r} sample={open} onClose={() => setOpen(null)} />}
    </>
  );
}

/** One validation image: ground truth (hollow), prediction (filled), a line from each to the other (red when the
 * point is outside thr × norm), and every point's error. */
function KptSampleModal({ jobId, report, sample, onClose }: { jobId: number; report: KeypointReport; sample: KptSample; onClose: () => void }) {
  const { t } = useTranslation();
  const [show, setShow] = useState({ gt: true, pred: true, err: true, edges: true });
  const [inst, setInst] = useState(0);
  const names = report.skeleton.keypoints;
  const edges = report.skeleton.edges;
  const W = sample.width || 1, H = sample.height || 1;
  const r = Math.max(W, H) / 160;
  const cur = sample.instances[inst];
  return (
    <Modal open onOpenChange={(o) => !o && onClose()} title={base(sample.file) ?? `#${sample.index}`} wide>
      <div className="flex flex-col gap-3 lg:flex-row" data-testid="kpt-viewer">
        <div className="relative min-w-0 flex-1">
          <img src={api.kptSampleUrl(jobId, sample.index)} alt={sample.file ?? ""} className="block w-full" />
          <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full">
            {sample.instances.map((it, n) => {
              const [bx, by, bw, bh] = it.bbox;
              const on = n === inst;
              return (
                <g key={n} opacity={on ? 1 : 0.45} data-testid="kpt-viewer-instance" onClick={() => setInst(n)}>
                  <rect x={bx} y={by} width={bw} height={bh} fill="transparent" stroke={it.pred ? "#9aa4b2" : "#ff5b5b"} strokeWidth={r / 3} strokeDasharray={it.pred ? undefined : `${r}`} />
                  {show.edges && show.gt && edges.map(([a, b], j) => (it.gt[a][2] > 0 && it.gt[b][2] > 0
                    ? <line key={`g${j}`} x1={it.gt[a][0]} y1={it.gt[a][1]} x2={it.gt[b][0]} y2={it.gt[b][1]} stroke="#3fc44f" strokeWidth={r / 3} strokeDasharray={`${r / 1.5}`} /> : null))}
                  {show.edges && show.pred && it.pred && edges.map(([a, b], j) => (
                    <line key={`p${j}`} x1={it.pred![a][0]} y1={it.pred![a][1]} x2={it.pred![b][0]} y2={it.pred![b][1]} stroke={kpColor(a)} strokeWidth={r / 2.5} />
                  ))}
                  {show.err && it.pred && it.gt.map((g, i) => (g[2] > 0 && it.correct[i] != null
                    ? <line key={`e${i}`} x1={g[0]} y1={g[1]} x2={it.pred![i][0]} y2={it.pred![i][1]} stroke={it.correct[i] ? "#ffffff" : "#ff3b3b"} strokeWidth={r / 3} data-testid="kpt-error-line" /> : null))}
                  {show.gt && it.gt.map((g, i) => (g[2] > 0
                    ? <circle key={`gc${i}`} cx={g[0]} cy={g[1]} r={r} fill="none" stroke="#3fc44f" strokeWidth={r / 2.5} strokeDasharray={g[2] === 1 ? `${r / 2}` : undefined}><title>{`GT ${names[i]} (${t(`kpt.v${g[2]}`)})`}</title></circle> : null))}
                  {show.pred && it.pred && it.pred.map((p, i) => (
                    <circle key={`pc${i}`} cx={p[0]} cy={p[1]} r={r * 0.8} fill={kpColor(i)} stroke="#000" strokeWidth={r / 5}>
                      <title>{`${names[i]} · ${t("exp.kpt_conf")} ${p[2].toFixed(2)}${it.errors[i] != null ? ` · ${it.errors[i]!.toFixed(1)} px` : ""}`}</title>
                    </circle>
                  ))}
                </g>
              );
            })}
          </svg>
        </div>
        <div className="w-full shrink-0 text-sm lg:w-72">
          <div className="mb-2 flex flex-wrap gap-x-3 gap-y-1 text-xs">
            {(["gt", "pred", "err", "edges"] as const).map((k) => (
              <label key={k} className="flex items-center gap-1"><input type="checkbox" checked={show[k]} onChange={(e) => setShow({ ...show, [k]: e.target.checked })} />{t(`exp.kpt_show_${k}`)}</label>
            ))}
          </div>
          {sample.instances.length > 1 && (
            <div role="radiogroup" className="mb-2 flex flex-wrap gap-1">
              {sample.instances.map((it, n) => (
                <button key={n} type="button" role="radio" aria-checked={inst === n} onClick={() => setInst(n)}
                  className={clsx("h-7 rounded-md px-2 text-xs", inst === n ? "bg-hover text-text" : "text-muted hover:text-text")}>#{n + 1} {pct(it.pck)}</button>
              ))}
            </div>
          )}
          {cur && (
            <>
              <p className="mt-0 mb-1 text-xs text-muted">{cur.pred ? t("exp.kpt_norm", { norm: cur.norm, tol: (report.pck_rule.thr * cur.norm).toFixed(1) }) : t("exp.kpt_missed")}</p>
              <table className="w-full text-xs" data-testid="kpt-viewer-errors">
                <thead><tr className="text-left text-muted"><th className="font-normal">{t("exp.kpt_keypoint")}</th><th className="text-right font-normal">{t("exp.kpt_err_px")}</th><th className="text-right font-normal">{t("exp.kpt_conf")}</th><th /></tr></thead>
                <tbody>
                  {names.map((n, i) => (
                    <tr key={i} className={clsx(cur.correct[i] === false && "text-red")}>
                      <td><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: kpColor(i) }} />{n}{cur.gt[i][2] === 1 ? ` (${t("kpt.v1_short")})` : ""}</td>
                      <td className="num text-right">{cur.errors[i] == null ? "—" : cur.errors[i]!.toFixed(1)}</td>
                      <td className="num text-right text-muted">{cur.pred ? cur.pred[i][2].toFixed(2) : "—"}</td>
                      <td className="text-right">{cur.correct[i] == null ? <span className="text-muted">{t("exp.kpt_not_counted")}</span> : cur.correct[i] ? "✓" : "✗"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </div>
    </Modal>
  );
}
