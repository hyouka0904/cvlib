// Results of a still-image pipeline: each image (the rendered overlay when the pipeline saved one) with
// its whole-image class, or every detection box numbered and linked to the class its crop was given.
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { api, type TrackingInfo } from "../lib/api";
import { MaskResults, maskOutputs } from "./MaskResults";
import { Card, Empty, ErrorBox, Loading } from "./ui";

export interface PipelineObject {
  index: number; box: number[] | null; det_label: number; det_score: number; det_name?: string;
  cls_label?: number; cls_name?: string; cls_score?: number; cls_top?: { label: number; name: string; score: number }[];
  crop_box?: number[]; class_id?: number; skip_reason?: string;
}
/** One detection of a detect → crop → keypoints pipeline: ``det_box`` [x1, y1, x2, y2] from the detector, ``box``
 * [x, y, w, h] the keypoints were estimated in, points in original image pixels (or why it has none). */
export interface KptObject {
  index: number; det_box: number[] | null; det_label: number; det_score: number; det_name?: string;
  box?: number[]; keypoints?: { name: string; x: number; y: number; score: number }[]; score?: number; skip_reason?: string;
}
export interface ImageRecord {
  sequence: string; frame: number; source: string;
  classification?: { label: number; name: string; score: number; top: { label: number; name: string; score: number }[] } | null;
  objects?: PipelineObject[];
  detections?: { box: number[]; score: number; label: number; name?: string }[];
  keypoints?: KptObject[]; skeleton?: string[]; skeleton_edges?: [number, number][]; width?: number; height?: number;
}

/** The lines of a JSON output, skipping blank ones. */
export function parseJsonl(text: string): ImageRecord[] {
  return text.split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as ImageRecord);
}

const stem = (p: string) => (p.split(/[\\/]/).pop() ?? p).replace(/\.[^.]+$/, "");

/** The saved image of record ``i`` of ``total``. The image output writes one file per input image in the
 * order the JSON output writes its lines, so with as many files as records the position decides (two
 * sources with the same file name are saved as ``name`` and ``name-2``); otherwise the file name. */
export function imageFor(rec: ImageRecord, files: string[], i = -1, total = -1): string | null {
  if (i >= 0 && total === files.length) return files[i] ?? null;
  const s = stem(rec.source);
  return files.find((f) => stem(f) === s) ?? null;
}

/** JSON outputs that carry classifications, and the image files the run saved. */
export function imageOutputs(info: TrackingInfo): { json: string[]; images: string[] } {
  const json: string[] = [], images: string[] = [];
  for (const [nid, o] of Object.entries(info.outputs)) {
    if (o.type === "json_output" && o.file) {
      const inputs = info.pipeline.nodes[nid]?.inputs ?? {};
      if (inputs.classifications || inputs.detections || inputs.keypoints) json.push(o.file);
    }
    if (o.type === "image_output" && Array.isArray(o.files)) images.push(...(o.files as string[]));
  }
  return { json, images };
}

const pct = (v?: number) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export function ImageResults({ job, info }: { job: number; info: TrackingInfo }) {
  const { t } = useTranslation();
  const { json, images } = useMemo(() => imageOutputs(info), [info]);
  const masks = useMemo(() => maskOutputs(info), [info]);
  const file = json[0];
  const res = useQuery({
    queryKey: ["pipeline-jsonl", job, file],
    queryFn: async () => parseJsonl(await api.fileText(job, `outputs/${file}`)),
    enabled: !!file, staleTime: Infinity,
  });
  const [pick, setPick] = useState(0);
  const [hl, setHl] = useState<number | null>(null);
  const [size, setSize] = useState<[number, number] | null>(null);
  if (!file && masks.length) return <MaskResults job={job} out={masks[0]} />;
  if (!file) return images.length ? <Gallery job={job} images={images} /> : <Card><Empty>{t("pres.nothing")}</Empty></Card>;
  if (res.isLoading) return <Loading />;
  if (res.error) return <ErrorBox error={res.error} onRetry={() => res.refetch()} />;
  const recs = res.data ?? [];
  if (!recs.length) return <Card><Empty>{t("pres.nothing")}</Empty></Card>;
  const at = Math.min(pick, recs.length - 1);
  const rec = recs[at];
  const img = imageFor(rec, images, at, recs.length);
  const objects = rec.objects ?? [];
  const kobjs = rec.keypoints ?? [];
  const hlBoxes = [...objects.filter((o) => o.box).map((o) => ({ index: o.index, box: o.box! })),
    ...kobjs.filter((o) => o.det_box).map((o) => ({ index: o.index, box: o.det_box! }))];
  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[14rem_1fr]">
      <Card title={t("pres.images", { count: recs.length })} className="xl:max-h-[75vh] xl:overflow-y-auto">
        <ul className="m-0 flex list-none flex-col gap-1 p-0" aria-label={t("pres.images", { count: recs.length })}>
          {recs.map((r, i) => (
            <li key={i}>
              <button type="button" aria-current={i === pick} onClick={() => { setPick(i); setHl(null); setSize(null); }}
                className={clsx("w-full truncate rounded-md px-2 py-1.5 text-left text-[13px]", i === pick ? "bg-accent-soft text-accent" : "hover:bg-hover")}>
                {stem(r.source)}
                <span className="ml-1 text-xs text-muted">{r.classification ? r.classification.name : r.objects ? `· ${r.objects.length}` : r.keypoints ? `· ${r.keypoints.length}` : ""}</span>
              </button>
            </li>
          ))}
        </ul>
      </Card>
      <div className="flex min-w-0 flex-col gap-5">
        <Card title={stem(rec.source)} extra={img ? <a href={api.fileUrl(job, `outputs/${img}`)} download>{t("inf.download")}</a> : undefined}>
          {img ? (
            <div className="relative w-full" style={{ maxWidth: size ? Math.min(760, size[0] * 3) : 760 }}>
              <img src={api.fileUrl(job, `outputs/${img}`)} alt={stem(rec.source)} className="block w-full rounded-lg" style={{ imageRendering: size && size[0] < 400 ? "pixelated" : undefined }}
                onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} />
              {size && hlBoxes.length > 0 && (
                <svg viewBox={`0 0 ${size[0]} ${size[1]}`} className="pointer-events-none absolute inset-0 h-full w-full" data-testid="box-links">
                  {hlBoxes.map((o) => (
                    <g key={o.index}>
                      <rect x={o.box[0]} y={o.box[1]} width={o.box[2] - o.box[0]} height={o.box[3] - o.box[1]} fill="none"
                        stroke={hl === o.index ? "#facc15" : "transparent"} strokeWidth={Math.max(2, size[0] / 150)} />
                    </g>
                  ))}
                </svg>
              )}
            </div>
          ) : <p className="m-0 text-sm text-muted">{t("pres.no_image")}</p>}
          {rec.classification !== undefined && (
            <div className="mt-3" data-testid="image-class">
              {rec.classification ? (
                <>
                  <div className="text-lg font-bold">{rec.classification.name} <span className="num text-sm font-normal text-muted">{pct(rec.classification.score)}</span></div>
                  <ol className="m-0 pl-5 text-sm">{rec.classification.top.map((c) => <li key={c.label}>{c.name} <span className="num text-muted">{pct(c.score)}</span></li>)}</ol>
                </>
              ) : <span className="text-sm text-muted">{t("common.none")}</span>}
            </div>
          )}
        </Card>
        {rec.keypoints && (
          <Card title={t("pres.kpt_objects", { count: kobjs.length })}>
            {!kobjs.length ? <Empty>{t("pres.no_detections")}</Empty> : (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[640px] text-sm" data-testid="kpt-object-table">
                  <thead>
                    <tr className="text-left text-xs text-muted">
                      {["#", t("pres.det_class"), t("pres.det_score"), t("pres.kpt_box"), t("pres.kpt_score"), t("pres.kpt_points")].map((h) => <th key={h} className="px-1.5 py-1 font-medium">{h}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {kobjs.map((o) => (
                      <tr key={o.index} tabIndex={0} onMouseEnter={() => setHl(o.index)} onMouseLeave={() => setHl(null)} onFocus={() => setHl(o.index)} onBlur={() => setHl(null)}
                        className={clsx("border-t border-line align-top", hl === o.index && "bg-hover")}>
                        <td className="num px-1.5 py-1 font-bold">{o.index + 1}</td>
                        <td className="px-1.5 py-1">{o.det_name ?? o.det_label}</td>
                        <td className="num px-1.5 py-1">{o.det_score.toFixed(3)}</td>
                        {o.skip_reason ? (
                          <td colSpan={3} className="px-1.5 py-1 text-muted" title={o.skip_reason}>{t(`pres.skip_${o.skip_reason}`, { defaultValue: o.skip_reason })}</td>
                        ) : (
                          <>
                            <td className="num px-1.5 py-1 text-xs text-muted">{o.box?.map((v) => Math.round(v)).join(", ")}</td>
                            <td className="num px-1.5 py-1">{pct(o.score)}</td>
                            <td className="px-1.5 py-1 text-xs">
                              <details><summary className="cursor-pointer">{t("pres.kpt_n_points", { count: o.keypoints?.length ?? 0 })}</summary>
                                <table className="w-full">{/* original image pixels */}
                                  <tbody>{(o.keypoints ?? []).map((p) => <tr key={p.name}><td>{p.name}</td><td className="num text-right">{p.x.toFixed(1)}, {p.y.toFixed(1)}</td><td className="num text-right text-muted">{p.score.toFixed(2)}</td></tr>)}</tbody>
                                </table>
                              </details>
                            </td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="mt-2 mb-0 text-xs text-muted">{t("pres.kpt_coords_hint")}</p>
          </Card>
        )}
        {rec.objects && (
          <Card title={t("pres.objects", { count: objects.length })}>
            {!objects.length ? <Empty>{t("pres.no_detections")}</Empty> : (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[640px] text-sm" data-testid="object-table">
                  <thead>
                    <tr className="text-left text-xs text-muted">
                      {["#", t("pres.det_class"), t("pres.det_score"), t("pres.cls_class"), t("pres.cls_score"), t("pres.box")].map((h) => <th key={h} className="px-1.5 py-1 font-medium">{h}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {objects.map((o) => (
                      <tr key={o.index} tabIndex={0} onMouseEnter={() => setHl(o.index)} onMouseLeave={() => setHl(null)} onFocus={() => setHl(o.index)} onBlur={() => setHl(null)}
                        className={clsx("border-t border-line", hl === o.index && "bg-hover")}>
                        <td className="num px-1.5 py-1 font-bold">{o.index + 1}</td>
                        <td className="px-1.5 py-1">{o.det_name ?? o.det_label}</td>
                        <td className="num px-1.5 py-1">{o.det_score.toFixed(3)}</td>
                        {o.skip_reason ? (
                          <td colSpan={2} className="px-1.5 py-1 text-muted" title={o.skip_reason}>{t(`pres.skip_${o.skip_reason}`, { defaultValue: o.skip_reason })}</td>
                        ) : (
                          <>
                            <td className="px-1.5 py-1 font-semibold">{o.cls_name}</td>
                            <td className="num px-1.5 py-1">{pct(o.cls_score)}</td>
                          </>
                        )}
                        <td className="num px-1.5 py-1 text-xs text-muted">{o.box ? o.box.map((v) => Math.round(v)).join(", ") : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="mt-2 mb-0 text-xs text-muted">{t("pres.coords_hint")}</p>
          </Card>
        )}
      </div>
    </div>
  );
}

function Gallery({ job, images }: { job: number; images: string[] }) {
  const { t } = useTranslation();
  return (
    <Card title={t("pres.images", { count: images.length })}>
      <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(200px,1fr))] gap-2 p-0">
        {images.map((f) => <li key={f}><a href={api.fileUrl(job, `outputs/${f}`)} target="_blank" rel="noreferrer"><img src={api.fileUrl(job, `outputs/${f}`)} alt={stem(f)} className="w-full rounded-lg" /></a></li>)}
      </ul>
    </Card>
  );
}
