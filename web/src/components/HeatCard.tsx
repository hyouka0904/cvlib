import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { analysisApi, type ExplainAsk, type HeatMethod } from "../lib/analysis";
import { Button, Card, ErrorBox, Field, compactCls } from "./ui";

/** What in the picture a part of the model responds to. */
export function HeatCard({ ask }: { ask: ExplainAsk }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [method, setMethod] = useState<HeatMethod>("gradcam");
  const [node, setNode] = useState("");
  const [wanted, setWanted] = useState("");
  const [alpha, setAlpha] = useState(0.55);
  const id = [ask.recipe, ask.weights, ask.overrides ?? ""];
  const parts = useQuery({ queryKey: ["explain-parts", ...id, ask.file, ask.second], queryFn: () => analysisApi.parts(ask), enabled: open, retry: false, gcTime: 0 });
  const heat = useMutation({ mutationFn: () => analysisApi.explain(ask, node, method, wanted === "" ? null : Number(wanted)) });
  const reset = heat.reset;
  const key = id.join("\n");
  useEffect(() => { setNode(""); setWanted(""); }, [key]);
  useEffect(() => reset(), [key, ask.file, ask.second, reset]); // a map of another picture must not stay
  const why = (p: { gradcam: string | null; attention: string | null }) => (method === "attention" ? p.attention : p.gradcam);
  const list = parts.data?.parts ?? [];
  const chosen = list.find((p) => p.id === node);
  const blocked = chosen ? why(chosen) : list.length > 0 && list.every(why) ? why(list[list.length - 1]) : null;
  const change = (m: HeatMethod) => { setMethod(m); setNode(""); };
  const h = heat.data;
  return (
    <Card title={t("heat.title")} extra={!open && <Button onClick={() => setOpen(true)}>{t("heat.open")}</Button>}>
      <p className="m-0 text-sm text-muted">{t("heat.limits")}</p>
      {open && (parts.error ? <div className="mt-3"><ErrorBox error={parts.error} /></div> : parts.isLoading ? <p className="mb-0 text-sm text-muted">{t("heat.reading")}</p> : parts.data && (
        <form className="mt-4 flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); heat.mutate(); }}>
          <div className="flex flex-wrap items-end gap-3">
            <Field label={t("heat.method")} htmlFor="heat-method">
              <select id="heat-method" className={compactCls} value={method} onChange={(e) => change(e.target.value as HeatMethod)}>{(["gradcam", "activation", "attention"] as const).map((m) => <option key={m} value={m}>{t(`heat.${m}`)}</option>)}</select>
            </Field>
            <Field label={t("heat.part")} htmlFor="heat-part">
              <select id="heat-part" className={`${compactCls} max-w-72 font-mono`} value={node} onChange={(e) => setNode(e.target.value)}>
                <option value="">{t("heat.auto")}</option>
                {list.map((p) => <option key={p.id} value={p.id} disabled={!!why(p)} title={why(p) ?? undefined}>{p.id} · {p.type}{p.shape ? ` ${p.shape.join("×")}` : ""}</option>)}
              </select>
            </Field>
            {method === "gradcam" && parts.data.classes.length > 0 && (
              <Field label={t("heat.class")} htmlFor="heat-class">
                <select id="heat-class" className={`${compactCls} max-w-56`} value={wanted} onChange={(e) => setWanted(e.target.value)}><option value="">{t("heat.predicted")}</option>{parts.data.classes.map((c, i) => <option key={i} value={i}>{c}</option>)}</select>
              </Field>)}
            <Button type="submit" variant="primary" disabled={heat.isPending || !!blocked}>{heat.isPending ? t("inf.running") : t("heat.show")}</Button>
          </div>
          <p className="m-0 text-xs text-muted">{t(`heat.${method}_what`)}</p>
          {blocked && <p className="m-0 text-sm text-gold">{blocked}</p>}
        </form>))}
      {heat.error && <div className="mt-3"><ErrorBox error={heat.error} /></div>}
      {h && open && (
        <div className="mt-4">
          <div className="relative" data-testid="heat"><img src={`data:image/png;base64,${h.image}`} alt="" className="block w-full rounded-lg" /><img src={`data:image/png;base64,${h.heat}`} alt={t("heat.alt", { node: h.node })} className="absolute inset-0 h-full w-full rounded-lg" style={{ opacity: alpha }} /></div>
          <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted">
            <span>{t("heat.of", { node: h.node, target: h.target || "—" })}</span><span className="num">{t("heat.grid", { h: h.grid[0], w: h.grid[1] })}</span>
            <span className="flex items-center gap-2">{t("heat.low")}<span aria-hidden="true" className="h-2.5 w-24 rounded" style={{ background: "linear-gradient(90deg,#000004,#57106e,#bc3754,#f98e09,#fcffa4)" }} />{t("heat.high")}</span>
            <label className="flex items-center gap-2">{t("mask.opacity")}<input type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} /></label>
            <a href={`data:image/png;base64,${h.heat}`} download={`heat-${h.node}.png`}>{t("heat.download")}</a>
          </div>
          {h.notes.map((n) => <p key={n} className="mb-0 mt-2 text-xs text-gold">{n}</p>)}
        </div>)}
    </Card>
  );
}
