import * as Dialog from "@radix-ui/react-dialog";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { analysisApi } from "../lib/analysis";
import { api, parseGrid, splitArgs, type JobKind } from "../lib/api";
import { useProjectOptions } from "../lib/options";
import { ExploreDialog } from "./ExploreDialog";
import { FineTune, NO_TUNING, useTeachers, writeTuning } from "./FineTune";
import { OwnTerms, readTerms, writeTerms, type Section, type Term } from "./OwnTerms";
import { PreviewResult } from "./PreviewResult";
import { RecipeOptions } from "./RecipeOptions";
import { StudyForm } from "./StudyForm";
import { TrialResult } from "./TrialResult";
import { IconX } from "./icons";
import { Button, ErrorBox, Field, WarningList, inputCls, textareaCls } from "./ui";

const KINDS: JobKind[] = ["train", "eval", "bench", "predict", "export"];

export function NewJobDialog({ open, onOpenChange, initialRecipe }: { open: boolean; onOpenChange: (o: boolean) => void; initialRecipe?: string | null }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: open });
  const system = useQuery({ queryKey: ["system"], queryFn: api.system, enabled: open });
  const [mode, setMode] = useState<"single" | "sweep" | "study">("single");
  const options = useProjectOptions();
  const [recipe, setRecipe] = useState(initialRecipe ?? "");
  const [kind, setKind] = useState<JobKind>("train");
  const [name, setName] = useState("");
  const [gpus, setGpus] = useState("");
  const [priority, setPriority] = useState("");
  const [overrides, setOverrides] = useState("");
  const [extra, setExtra] = useState("");
  const [grid, setGrid] = useState("");

  useEffect(() => {
    if (initialRecipe) setRecipe(initialRecipe);
  }, [initialRecipe]);
  useEffect(() => {
    if (!recipe && recipes.data?.length && !options.isPending) setRecipe((recipes.data.find((r) => r.id === options.data?.practice?.recipe) ?? recipes.data.find((r) => r.name.endsWith("_smoke")) ?? recipes.data[0]).id);
  }, [recipes.data, recipe, options.isPending, options.data]);

  const gridParsed = useMemo(() => {
    if (mode !== "sweep") return null;
    try {
      const g = parseGrid(grid);
      return { grid: g, count: Object.values(g).reduce((n, v) => n * v.length, Object.keys(g).length ? 1 : 0), error: null };
    } catch (e) {
      return { grid: null, count: 0, error: (e as Error).message };
    }
  }, [grid, mode]);

  const chosen = recipes.data?.find((r) => r.id === recipe);
  const [edited, setEdited] = useState<Partial<Record<Section, Term[]>>>({});
  const [tuning, setTuning] = useState(NO_TUNING);
  useEffect(() => { setEdited({}); setTuning(NO_TUNING); }, [recipe]);
  const teachers = useTeachers(open);
  const terms = (s: Section) => edited[s] ?? readTerms(chosen?.[s]) ?? [];
  const sections: Section[] = !chosen || chosen.experiment ? [] : kind === "train" ? ["losses", "metrics"] : kind === "eval" ? ["metrics"] : [];
  const typed = overrides.split("\n").map((l) => l.trim()).filter(Boolean);
  const tuned = kind === "train" ? writeTuning(tuning, (id) => teachers.find((j) => j.id === id)?.work_dir) : [];
  const allOverrides = [...tuned, ...sections.filter((s) => edited[s]).map((s) => writeTerms(s, edited[s]!)), ...typed];
  // of a sweep, its first point
  const tryOverrides = [...allOverrides, ...(mode === "sweep" ? Object.entries(gridParsed?.grid ?? {}).map(([k, v]) => `${k}=${typeof v[0] === "string" ? v[0] : JSON.stringify(v[0])}`) : [])];
  const tryKey = JSON.stringify([recipe, tryOverrides]);
  const [tried, setTried] = useState<string | null>(null);
  const attempt = useMutation({ mutationFn: () => api.tryRecipe(recipe, tryOverrides), onSettled: () => setTried(tryKey) });
  const isTried = tried === tryKey;
  const [seen, setSeen] = useState<string | null>(null);
  const preview = useMutation({ mutationFn: () => api.previewRecipe(recipe, tryOverrides), onSettled: () => setSeen(tryKey) });
  const [exploring, setExploring] = useState(false);
  const measure = useMutation({
    mutationFn: () => analysisApi.add({ analysis: "profile", jobs: [], options: { recipe, set: tryOverrides } }),
    onSuccess: (job) => { void qc.invalidateQueries({ queryKey: ["jobs"] }); onOpenChange(false); navigate(`/experiments/${job.id}`); },
  });
  // the user's own code is tried out before it waits in the queue, only to fail there
  const hasOwn = kind === "train" && (!!chosen?.own?.length || allOverrides.some((o) => /^(losses|metrics|experiment|args|model)\b/.test(o)));

  const submit = useMutation({
    mutationFn: async () => {
      const body = {
        recipe, kind, name: name.trim() || null,
        gpus: gpus === "" ? null : Number(gpus), priority: priority === "" ? null : Number(priority),
        overrides: allOverrides, extra_args: splitArgs(extra),
      };
      if (mode === "sweep") {
        const res = await api.addSweep({ ...body, grid: gridParsed?.grid ?? {} });
        return { id: res.jobs[0]?.id, warnings: res.warnings ?? [] };
      }
      const job = await api.addJob(body);
      return { id: job.id, warnings: job.warnings ?? [] };
    },
    onSuccess: ({ id, warnings }) => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      if (warnings.length) return; // queued, but keep the dialog open so the warnings are read
      onOpenChange(false);
      if (id && mode === "single") navigate(`/experiments/${id}`);
    },
  });

  const maxGpus = system.data?.scheduler.gpus.length ?? 0;
  const busy = submit.isPending || attempt.isPending || preview.isPending || measure.isPending;
  const canSubmit = recipe && !busy && mode !== "study" && (mode === "single" || (gridParsed?.count ?? 0) > 0);

  const go = async () => {
    if (hasOwn && !isTried) {
      const r = await attempt.mutateAsync().catch(() => null);
      if (!r?.ok) return; // shown; the next press queues it anyway
    }
    submit.mutate();
  };

  const advanced = (
    <details className="rounded-lg border border-line2 px-3 py-2">
      <summary className="cursor-pointer text-sm">{t("exp.advanced")}</summary>
      <div className="mt-3 flex flex-col gap-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Field label={t("exp.gpus")} htmlFor="nj-gpus">
            <select id="nj-gpus" className={inputCls} value={gpus} onChange={(e) => setGpus(e.target.value)}>
              <option value="">{t("exp.gpus_auto")}</option>
              {Array.from({ length: maxGpus + 1 }, (_, i) => <option key={i} value={i}>{i}</option>)}
            </select>
          </Field>
          <Field label={t("exp.priority")} hint={t("exp.priority_hint")} htmlFor="nj-pri">
            <input id="nj-pri" type="number" className={inputCls} value={priority} onChange={(e) => setPriority(e.target.value)} placeholder={kind === "train" ? "0" : "10"} />
          </Field>
        </div>
        {mode !== "study" && <Field label={t("exp.extra")} hint={t("exp.extra_hint")} htmlFor="nj-extra">
          <input id="nj-extra" className={clsx(inputCls, "font-mono")} value={extra} onChange={(e) => setExtra(e.target.value)} />
        </Field>}
      </div>
    </details>
  );

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-20 bg-black/50" />
        <Dialog.Content aria-describedby={undefined} className="fixed top-1/2 left-1/2 z-30 max-h-[92vh] w-[min(640px,calc(100vw-24px))] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-[14px] border border-line bg-panel p-6">
          <div className="mb-4 flex items-center">
            <Dialog.Title className="m-0 text-lg font-bold">{t("exp.new")}</Dialog.Title>
            <Dialog.Close aria-label={t("common.close")} className="ml-auto flex h-10 w-10 items-center justify-center rounded-lg text-muted hover:bg-hover"><IconX /></Dialog.Close>
          </div>
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (canSubmit) void go(); }}>
            <div role="radiogroup" className="flex gap-1 rounded-[10px] bg-inner p-1">
              {(["single", "sweep", "study"] as const).map((m) => (
                <button key={m} type="button" role="radio" aria-checked={mode === m} onClick={() => setMode(m)}
                  className={clsx("h-9 flex-1 rounded-lg text-sm", mode === m ? "bg-panel text-text shadow" : "text-muted")}>
                  {t(`exp.${m}`)}
                </button>
              ))}
            </div>
            <Field label={t("exp.recipe")} htmlFor="nj-recipe">
              <select id="nj-recipe" className={inputCls} value={recipe} onChange={(e) => setRecipe(e.target.value)}>
                <RecipeOptions recipes={recipes.data ?? []} label={(r) => (r.id.startsWith("builtin/") ? r.name : `${r.name} (${r.id.split("/")[0]})`)} />
              </select>
              {(kind === "train" || mode === "study") && <p className="mt-1.5 mb-0 text-xs text-muted">{t("exp.own_data")} <Link to="/data" onClick={() => onOpenChange(false)}>{t("exp.own_data_link")} →</Link></p>}
            </Field>
            {mode !== "study" && <Field label={t("exp.kind")} htmlFor="nj-kind">
              <select id="nj-kind" className={inputCls} value={kind} onChange={(e) => setKind(e.target.value as JobKind)}>
                {KINDS.map((k) => <option key={k} value={k}>{t(`kind.${k}`)}</option>)}
              </select>
            </Field>}
            {mode === "study" && advanced}
            {mode === "study" ? recipe && <StudyForm recipe={recipe} gpus={gpus === "" ? null : Number(gpus)} priority={priority === "" ? null : Number(priority)} onClose={() => onOpenChange(false)} /> : <>
            <Field label={t("exp.name")} htmlFor="nj-name">
              <input id="nj-name" className={inputCls} value={name} onChange={(e) => setName(e.target.value)} placeholder={t("exp.name_ph")} />
            </Field>
            {mode === "sweep" && (
              <Field label={t("exp.grid")} hint={gridParsed?.error ?? t("exp.grid_count", { n: gridParsed?.count ?? 0 })} htmlFor="nj-grid">
                <textarea id="nj-grid" className={textareaCls} value={grid} onChange={(e) => setGrid(e.target.value)} placeholder={"optim.lr=0.005,0.01\ntrain.batch=16,32"} />
              </Field>
            )}
            {sections.map((s) => <OwnTerms key={s} section={s} terms={terms(s)} onChange={(x) => setEdited((e) => ({ ...e, [s]: x }))} />)}
            {kind === "train" && <FineTune value={tuning} onChange={setTuning} teachers={teachers} own={!!chosen?.experiment} />}
            <Field label={t("exp.overrides")} hint={t("exp.overrides_hint")} htmlFor="nj-ov">
              <textarea id="nj-ov" className={textareaCls} value={overrides} onChange={(e) => setOverrides(e.target.value)} placeholder="schedule.epochs=50" />
            </Field>
            {advanced}
            {kind === "train" && (
              <div role="group" aria-label={t("pv.before")} className="flex flex-wrap items-center gap-2 text-[13px]">
                <span className="text-muted">{t("pv.before")}</span>
                <Button title={t("pv.hint")} disabled={!canSubmit} onClick={() => preview.mutate()}>{t(preview.isPending ? "pv.running" : "pv.run")}</Button>
                <Button title={t("ex.what")} disabled={!canSubmit} onClick={() => setExploring(true)}>{t("ex.open")}</Button>
                <Button title={t("trial.hint")} disabled={!canSubmit} onClick={() => attempt.mutate()}>{t(attempt.isPending ? "trial.running" : "trial.run")}</Button>
                <Button title={t("pf.hint")} disabled={!canSubmit} onClick={() => measure.mutate()}>{t("pf.open")}</Button>
              </div>)}
            {seen === tryKey && preview.data && <PreviewResult preview={preview.data} />}
            {seen === tryKey && preview.error && <ErrorBox error={preview.error} />}
            {measure.error && <ErrorBox error={measure.error} />}
            {isTried && attempt.data && <TrialResult trial={attempt.data} />}
            {isTried && attempt.error && <ErrorBox error={attempt.error} />}
            {submit.error && <ErrorBox error={submit.error} />}
            {submit.data && submit.data.warnings.length > 0 && (
              <>
                <WarningList items={submit.data.warnings} />
                <p role="status" className="m-0 text-sm text-accent">{t("data.queued")} {submit.data.id != null && <a href={`/experiments/${submit.data.id}`} onClick={(e) => { e.preventDefault(); onOpenChange(false); navigate(`/experiments/${submit.data!.id}`); }}>#{submit.data.id}</a>}</p>
              </>
            )}
            <div className="flex flex-wrap justify-end gap-3">
              <Dialog.Close asChild><Button variant="ghost">{t("common.cancel")}</Button></Dialog.Close>
              <Button type="submit" variant="primary" disabled={!canSubmit}>{t(submit.isPending ? "exp.submitting" : hasOwn && isTried && !attempt.data?.ok ? "trial.anyway" : "exp.submit")}</Button>
            </div>
            </>}
          </form>
          {exploring && <ExploreDialog source={{ recipe, set: tryOverrides }} name={chosen?.name ?? recipe} onClose={() => setExploring(false)} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
