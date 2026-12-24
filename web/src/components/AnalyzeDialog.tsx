import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";
import clsx from "clsx";

import { analysisApi, type AnalysisKind } from "../lib/analysis";
import { Modal } from "./Modal";
import { Button, ErrorBox, Field, inputCls, textareaCls } from "./ui";

const KINDS: AnalysisKind[] = ["robust", "features", "pictures"];

/** Queues an analysis of finished trainings and evaluations. `samples`: draw these. */
export function AnalyzeDialog({ jobs, samples, open, onOpenChange }: { jobs: { id: number; name: string }[]; samples?: string[]; open: boolean; onOpenChange: (o: boolean) => void }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const options = useQuery({ queryKey: ["analysis-options"], queryFn: analysisApi.options, enabled: open });
  const [picked, setPicked] = useState<AnalysisKind>("robust");
  const kind = samples ? "pictures" : picked;
  const [limit, setLimit] = useState("");
  const [off, setOff] = useState<string[]>([]);
  const [strengths, setStrengths] = useState<number[]>([1, 2, 3, 4, 5]);
  const [seed, setSeed] = useState("0");
  const [node, setNode] = useState("");
  const [count, setCount] = useState("12");
  const [keys, setKeys] = useState("");
  const [conf, setConf] = useState("0.3");
  const all = options.data?.corruptions ?? [];
  const on = all.filter((c) => !off.includes(c.name)).map((c) => c.name);
  const groups = [...new Set(all.map((c) => c.group))];
  const named = samples ?? keys.split("\n").map((k) => k.trim()).filter(Boolean);
  const add = useMutation({
    mutationFn: () => {
      const o: Record<string, unknown> = limit.trim() ? { limit: Number(limit) } : {};
      if (kind === "robust") Object.assign(o, { corruptions: on, strengths, seed: Number(seed) || 0 });
      if (kind === "features" && node.trim()) o.node = node.trim();
      if (kind === "pictures") Object.assign(o, { conf: Number(conf), ...(named.length ? { samples: named } : { count: Number(count) }) });
      return analysisApi.add({ analysis: kind, jobs: jobs.map((j) => j.id), options: o });
    },
    onSuccess: (job) => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      onOpenChange(false);
      navigate(`/experiments/${job.id}`);
    },
  });
  const many = options.data != null && jobs.length > options.data.max_models;
  const ready = !many && (kind !== "robust" || (on.length > 0 && strengths.length > 0));
  const check = "h-4 w-4 accent-[var(--accent)]";
  return (
    <Modal open={open} onOpenChange={onOpenChange} title={t("an.title")} wide>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (ready) add.mutate(); }}>
        <p className="m-0 text-sm text-muted">{jobs.map((j) => `#${j.id} ${j.name}`).join(" · ")}</p>
        {!samples && (
          <div role="radiogroup" aria-label={t("an.which")} className="grid gap-2 sm:grid-cols-3">
            {KINDS.map((k) => (
              <button key={k} type="button" role="radio" aria-checked={kind === k} onClick={() => setPicked(k)}
                className={clsx("rounded-[10px] border p-3 text-left text-sm", kind === k ? "border-accent bg-accent-soft" : "border-line2 hover:bg-hover")}>
                <b className="block">{t(`an.${k}`)}</b><span className="text-xs text-muted">{t(`an.${k}_what`)}</span>
              </button>
            ))}
          </div>)}
        {samples && <p className="m-0 text-sm">{t("an.these_samples", { n: samples.length })}</p>}
        {kind === "robust" && (
          <>
            <fieldset className="m-0 border-0 p-0">
              <legend className="mb-1 p-0 text-sm text-muted">{t("an.disturb")}</legend>
              {options.error && <ErrorBox error={options.error} />}
              <div className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
                {groups.map((g) => (
                  <div key={g} className="text-sm">
                    <div className="text-xs text-muted">{t(`an.group_${g}`)}</div>
                    <div className="flex flex-wrap gap-x-4 gap-y-1">
                      {all.filter((c) => c.group === g).map((c) => (
                        <label key={c.name} className="flex items-center gap-1.5"><input type="checkbox" className={check} checked={!off.includes(c.name)} onChange={(e) => setOff(e.target.checked ? off.filter((n) => n !== c.name) : [...off, c.name])} />{t(`an.c_${c.name.replace(/\./g, "_")}`, { defaultValue: c.name })}</label>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
              <p className="mb-0 mt-2 text-xs text-muted">{t("an.own_hint")}</p>
            </fieldset>
            <div className="grid gap-4 sm:grid-cols-2">
              <fieldset className="m-0 border-0 p-0 text-sm">
                <legend className="mb-1 p-0 text-muted">{t("an.strengths")}</legend>
                <div className="flex h-10 items-center gap-4">{(options.data?.strengths ?? []).map((s) => <label key={s} className="flex items-center gap-1.5"><input type="checkbox" className={check} checked={strengths.includes(s)} onChange={(e) => setStrengths(e.target.checked ? [...strengths, s].sort() : strengths.filter((x) => x !== s))} />{s}</label>)}</div>
              </fieldset>
              <Field label={t("an.seed")} htmlFor="an-seed" hint={t("an.seed_hint")}><input id="an-seed" type="number" min={0} className={inputCls} value={seed} onChange={(e) => setSeed(e.target.value)} /></Field>
            </div>
            <p className="m-0 text-xs text-muted">{t("an.evaluations", { n: jobs.length * (1 + on.length * strengths.length) })}</p>
          </>
        )}
        {kind === "features" && <Field label={t("an.node")} htmlFor="an-node" hint={t("an.node_hint")}><input id="an-node" className={`${inputCls} font-mono`} value={node} onChange={(e) => setNode(e.target.value)} placeholder="res5" /></Field>}
        {kind === "pictures" && (
          <div className="grid gap-4 sm:grid-cols-2">
            {!samples && <Field label={t("an.count")} htmlFor="an-count" hint={t("an.count_hint")}><input id="an-count" type="number" min={1} max={options.data?.max_samples} className={inputCls} value={count} disabled={named.length > 0} onChange={(e) => setCount(e.target.value)} /></Field>}
            <Field label={t("an.conf")} htmlFor="an-conf" hint={t("an.conf_hint")}><input id="an-conf" type="number" min={0} max={1} step={0.05} className={inputCls} value={conf} onChange={(e) => setConf(e.target.value)} /></Field>
            {!samples && <div className="sm:col-span-2"><Field label={t("an.keys")} htmlFor="an-keys" hint={t("an.keys_hint")}><textarea id="an-keys" className={textareaCls} value={keys} onChange={(e) => setKeys(e.target.value)} /></Field></div>}
          </div>)}
        <Field label={t("an.limit")} htmlFor="an-limit" hint={t(kind === "features" ? "an.limit_features" : "an.limit_hint")}><input id="an-limit" type="number" min={1} className={inputCls} value={limit} onChange={(e) => setLimit(e.target.value)} /></Field>
        {many && <ErrorBox error={t("an.too_many", { n: options.data?.max_models })} />}
        {add.error && <ErrorBox error={add.error} />}
        <div className="flex justify-end gap-2">
          <Button type="button" onClick={() => onOpenChange(false)}>{t("common.cancel")}</Button>
          <Button type="submit" variant="primary" disabled={!ready || add.isPending}>{add.isPending ? t("exp.submitting") : t("exp.submit")}</Button>
        </div>
      </form>
    </Modal>
  );
}

/** The button for it. */
export function AnalyzeButton({ jobs, samples, label }: { jobs: { id: number; name: string }[]; samples?: string[]; label?: string }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button onClick={() => setOpen(true)}>{label ?? t("an.open")}</Button>
      {open && <AnalyzeDialog jobs={jobs} samples={samples} open onOpenChange={setOpen} />}
    </>
  );
}
