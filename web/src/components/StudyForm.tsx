import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";

import { api, type StudySpec } from "../lib/api";
import { fmtParams } from "../lib/format";
import { parseVariants, removable, withoutVariants } from "../lib/study";
import { Button, ErrorBox, Field, Loading, WarningList, inputCls, textareaCls } from "./ui";

/** Several seeds of a recipe and of its variants, as one study. */
export function StudyForm({ recipe, gpus, priority, onClose }: { recipe: string; gpus: number | null; priority: number | null; onClose: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [seeds, setSeeds] = useState("3");
  const [ticked, setTicked] = useState<string[]>([]);
  const [more, setMore] = useState("");
  const [common, setCommon] = useState("");
  const [stop, setStop] = useState(false);
  const [after, setAfter] = useState("30");
  const [margin, setMargin] = useState("10");
  const [tryFirst, setTryFirst] = useState(false);
  useEffect(() => setTicked([]), [recipe]);

  const set = useMemo(() => common.split("\n").map((l) => l.trim()).filter(Boolean), [common]);
  const [asked, setAsked] = useState<string[]>([]); // the settings the list of parts was made with
  const parts = useQuery({ queryKey: ["study-parts", recipe, asked], queryFn: () => api.studyParts(recipe, asked), enabled: !!recipe, retry: false });
  const groups = parts.data ? removable(parts.data) : [];

  const built = useMemo((): { spec: StudySpec | null; error: string | null } => {
    const list = seeds.split(",").map((s) => s.trim()).filter(Boolean);
    if (!list.length || list.some((s) => !/^\d+$/.test(s))) return { spec: null, error: t("study.bad_seeds") };
    const rule = { after: Number(after) / 100, margin: Number(margin) / 100, others: 3 };
    if (stop && !(rule.after >= 0 && rule.after < 1 && rule.margin >= 0 && after !== "" && margin !== "")) return { spec: null, error: t("study.bad_stop") };
    try {
      const own = parseVariants(more);
      const taken = withoutVariants(ticked, (part) => t("study.without", { part }));
      const twice = Object.keys(own).find((k) => k in taken);
      if (twice) return { spec: null, error: t("study.twice", { name: twice }) };
      return { error: null, spec: { recipe, name: name.trim() || null, seeds: list.length === 1 ? Number(list[0]) : list.map(Number), baseline: t("study.baseline"), set, variants: { ...taken, ...own }, stop: stop ? rule : null } };
    } catch (e) {
      return { spec: null, error: t("study.bad_line", { line: (e as Error).message }) };
    }
  }, [seeds, more, ticked, recipe, name, set, stop, after, margin, t]);

  const key = JSON.stringify(built.spec);
  const check = useMutation({ mutationFn: (s: StudySpec) => api.checkStudy(s) });
  const add = useMutation({
    mutationFn: (s: StudySpec) => api.addStudy({ study: s, gpus, priority, try_first: tryFirst }),
    onSuccess: ({ id }) => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      onClose();
      navigate(`/studies/${id}`);
    },
  });
  const checked = check.variables && JSON.stringify(check.variables) === key;
  const plan = checked ? check.data : undefined;
  const busy = check.isPending || add.isPending;
  const count = built.spec ? (Object.keys(built.spec.variants).length + 1) * (Array.isArray(built.spec.seeds) ? built.spec.seeds.length : built.spec.seeds) : 0;
  const shared = plan?.variants[0]?.warnings.filter((w) => plan.variants.every((v) => v.warnings.includes(w))) ?? [];

  return (
    <div className="flex flex-col gap-4" data-testid="study-form">
      <p className="m-0 text-sm text-muted">{t("study.intro")}</p>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <Field label={t("study.seeds")} hint={t("study.seeds_hint")} htmlFor="st-seeds"><input id="st-seeds" className={inputCls} value={seeds} onChange={(e) => setSeeds(e.target.value)} /></Field>
        <Field label={t("exp.name")} htmlFor="st-name"><input id="st-name" className={inputCls} maxLength={120} value={name} onChange={(e) => setName(e.target.value)} placeholder={t("exp.name_ph")} /></Field>
      </div>
      <fieldset className="m-0 min-w-0 rounded-lg border border-line p-3">
        <legend className="px-1 text-sm">{t("study.take_out")}</legend>
        <p className="mt-0 mb-2 text-xs text-muted">{t("study.take_out_hint")}</p>
        {parts.isLoading && <Loading />}
        {parts.error && <ErrorBox error={parts.error} onRetry={() => parts.refetch()} />}
        {parts.data && groups.length === 0 && <p className="m-0 text-sm text-muted">{t("study.nothing")}</p>}
        {groups.map((g) => (
          <details key={g.group} open={g.items.length <= 12} className="mb-1">
            <summary className="cursor-pointer py-1 text-sm">{t(`study.${g.group}`)} ({g.items.filter((i) => ticked.includes(i.without)).length}/{g.items.length})</summary>
            <ul className="m-0 grid max-h-56 list-none grid-cols-1 gap-x-4 overflow-y-auto p-0 sm:grid-cols-2">
              {g.items.map((i) => (
                <li key={i.without} className="min-w-0 py-1 text-sm">
                  <label className={`flex items-start gap-2 ${i.problem ? "text-muted" : ""}`} title={i.problem || undefined}>
                    <input type="checkbox" className="mt-1 h-4 w-4 shrink-0 accent-[var(--accent)]" disabled={!!i.problem} checked={ticked.includes(i.without)}
                      onChange={(e) => setTicked((s) => (e.target.checked ? [...s, i.without] : s.filter((x) => x !== i.without)))} />
                    <span className="min-w-0 break-words">{i.label} <span className="text-xs text-muted">{i.problem ? t("study.cannot", { why: i.problem }) : i.detail}</span></span>
                  </label>
                </li>
              ))}
            </ul>
          </details>
        ))}
      </fieldset>
      <Field label={t("study.more")} hint={t("study.more_hint")} htmlFor="st-more">
        <textarea id="st-more" className={textareaCls} value={more} onChange={(e) => setMore(e.target.value)} placeholder={"lr 0.02: optim.lr=0.02\nother model: recipe=rtmdet_s_coco\nReLU: node:act.type=my_file.ReLU"} />
      </Field>
      <Field label={t("study.common")} hint={t("exp.overrides_hint")} htmlFor="st-set">
        <textarea id="st-set" className={textareaCls} value={common} onChange={(e) => setCommon(e.target.value)} onBlur={() => setAsked(set)} placeholder="schedule.epochs=50" />
      </Field>
      <div className="rounded-lg border border-line p-3 text-sm">
        <label className="flex items-center gap-2"><input type="checkbox" className="h-4 w-4 accent-[var(--accent)]" checked={stop} onChange={(e) => setStop(e.target.checked)} />{t("study.stop")}</label>
        <p className="mt-1 mb-0 text-xs text-muted">{t("study.stop_hint")}</p>
        {stop && (
          <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <Field label={t("study.after")} htmlFor="st-after"><input id="st-after" type="number" min={0} max={99} className={inputCls} value={after} onChange={(e) => setAfter(e.target.value)} /></Field>
            <Field label={t("study.margin")} htmlFor="st-margin"><input id="st-margin" type="number" min={0} className={inputCls} value={margin} onChange={(e) => setMargin(e.target.value)} /></Field>
          </div>)}
      </div>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" className="h-4 w-4 accent-[var(--accent)]" checked={tryFirst} onChange={(e) => setTryFirst(e.target.checked)} />{t("study.try_first")}</label>
      {built.error && <p role="alert" className="m-0 text-sm text-red">{built.error}</p>}
      {plan && (
        <section aria-label={t("study.plan")} data-testid="study-plan" className="rounded-lg border border-line p-3 text-sm">
          <p className="mt-0 mb-2">{t("study.count", { variants: plan.variants.length, seeds: plan.seeds.length, n: plan.jobs })}</p>
          <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
            {plan.variants.map((v) => (
              <li key={v.name}>
                <span className={v.errors.length ? "text-red" : ""}>{v.errors.length ? "✗" : "✓"} {v.name}</span>{v.params != null && <span className="ml-2 text-xs text-muted">{fmtParams(v.params)}</span>}
                {v.errors.map((e) => <span key={e} role="alert" className="block break-words text-xs text-red">{e}</span>)}
                {v.warnings.filter((w) => !shared.includes(w)).map((w) => <span key={w} className="block break-words text-xs text-gold">{w}</span>)}
              </li>
            ))}
          </ul>
          {shared.length > 0 && <div className="mt-2"><WarningList items={shared} /></div>}
        </section>)}
      {checked && check.error && <ErrorBox error={check.error} />}
      {add.error && <ErrorBox error={add.error} />}
      <div className="flex flex-wrap justify-end gap-3">
        <Button type="button" className="mr-auto" disabled={!built.spec || busy} onClick={() => check.mutate(built.spec!)}>{t(check.isPending ? "study.checking" : "study.check")}</Button>
        <Button type="button" variant="ghost" onClick={onClose}>{t("common.cancel")}</Button>
        <Button type="button" variant="primary" disabled={!built.spec || count < 2 || busy || !!plan?.errors.length} onClick={() => add.mutate(built.spec!)}>{t(add.isPending ? "exp.submitting" : "study.submit", { n: count })}</Button>
      </div>
    </div>
  );
}
