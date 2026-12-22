// Results of a semantic segmentation pipeline (mask_output): per image the colour overlay, the colour mask
// and the class-id PNG, with the class map the masks use.
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { api, type TrackingInfo } from "../lib/api";
import { Card, Empty } from "./ui";

export interface MaskOutput { node: string; files: string[]; overlays: string[]; colors: string[]; classes?: string }

const stem = (p: string) => (p.split(/[\\/]/).pop() ?? p).replace(/\.[^.]+$/, "");

/** The mask outputs of a run. */
export function maskOutputs(info: TrackingInfo): MaskOutput[] {
  return Object.entries(info.outputs).filter(([, o]) => o.type === "mask_output" && Array.isArray(o.files)).map(([node, o]) => ({
    node, files: o.files as string[], overlays: o.overlays ?? [], colors: o.colors ?? [], classes: o.classes,
  }));
}

/** The file of ``list`` for the same image as ``mask`` (outputs share the image's stem). */
export function sameImage(mask: string, list: string[]): string | null {
  const s = stem(mask);
  return list.find((f) => stem(f) === s) ?? null;
}

export function MaskResults({ job, out }: { job: number; out: MaskOutput }) {
  const { t } = useTranslation();
  const [pick, setPick] = useState(0);
  const [view, setView] = useState<"overlay" | "color" | "mask">(out.overlays.length ? "overlay" : out.colors.length ? "color" : "mask");
  const classes = useQuery({
    queryKey: ["pipeline-classes", job, out.classes],
    queryFn: async () => (await (await fetch(api.fileUrl(job, `outputs/${out.classes}`))).json()) as { classes: { id: number; name: string; color: string }[]; ignore_value: number },
    enabled: !!out.classes, staleTime: Infinity,
  });
  if (!out.files.length) return <Card><Empty>{t("pres.nothing")}</Empty></Card>;
  const mask = out.files[Math.min(pick, out.files.length - 1)];
  const shown = view === "overlay" ? sameImage(mask, out.overlays) : view === "color" ? sameImage(mask, out.colors) : mask;
  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[14rem_1fr]">
      <Card title={t("pres.images", { count: out.files.length })} className="xl:max-h-[75vh] xl:overflow-y-auto">
        <ul className="m-0 flex list-none flex-col gap-1 p-0" aria-label={t("pres.images", { count: out.files.length })}>
          {out.files.map((f, i) => (
            <li key={f}>
              <button type="button" aria-current={i === pick} onClick={() => setPick(i)}
                className={clsx("w-full truncate rounded-md px-2 py-1.5 text-left text-[13px]", i === pick ? "bg-accent-soft text-accent" : "hover:bg-hover")}>{stem(f)}</button>
            </li>
          ))}
        </ul>
      </Card>
      <div className="flex min-w-0 flex-col gap-5">
        <Card title={stem(mask)} extra={
          <div className="flex items-center gap-3 text-sm">
            <div role="radiogroup" aria-label={t("pres.mask_view")} className="flex overflow-hidden rounded-lg border border-line2">
              {(["overlay", "color", "mask"] as const).filter((v) => v === "mask" || (v === "overlay" ? out.overlays.length : out.colors.length)).map((v) => (
                <button key={v} type="button" role="radio" aria-checked={view === v} onClick={() => setView(v)} className={clsx("h-8 px-2.5 text-xs", view === v ? "bg-hover text-text" : "text-muted")}>{t(`pres.mask_${v}`)}</button>
              ))}
            </div>
            <a href={api.fileUrl(job, `outputs/${mask}`)} download>{t("pres.download_mask")}</a>
          </div>
        }>
          {shown ? <img src={api.fileUrl(job, `outputs/${shown}`)} alt={stem(mask)} data-testid="mask-result" className="block w-full max-w-[760px] rounded-lg [image-rendering:pixelated]" style={view === "mask" ? { filter: "brightness(40)" } : undefined} />
            : <p className="m-0 text-sm text-muted">{t("pres.no_image")}</p>}
          {view === "mask" && <p className="mt-2 mb-0 text-xs text-muted">{t("pres.mask_ids_hint")}</p>}
        </Card>
        <Card title={t("pres.class_map")} extra={out.classes ? <a href={api.fileUrl(job, `outputs/${out.classes}`)} download>classes.json</a> : undefined}>
          {classes.data ? (
            <ul className="m-0 flex list-none flex-wrap gap-x-4 gap-y-1.5 p-0 text-sm" data-testid="mask-classes">
              {classes.data.classes.map((c) => <li key={c.id} className="flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm" style={{ background: c.color }} />{c.name}<span className="num text-xs text-muted">= {c.id}</span></li>)}
              <li className="flex items-center gap-1.5 text-muted"><span className="h-3 w-3 rounded-sm border border-line2" />{t("mask.unlabelled")}<span className="num text-xs">= {classes.data.ignore_value}</span></li>
            </ul>
          ) : <Empty>{t("common.none")}</Empty>}
        </Card>
      </div>
    </div>
  );
}
