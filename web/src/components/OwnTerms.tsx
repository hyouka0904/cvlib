// Own losses and metrics of a training: which functions of the user's take part, with weight or direction.
import clsx from "clsx";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import type { OwnFunction } from "../lib/api";
import { useModules } from "../lib/modules";
import { compactCls } from "./ui";

export type Section = "losses" | "metrics";
export interface Term { type: string; weight: string; better: "higher" | "lower"; args: string; rest: Record<string, unknown> }

/** The entries of a recipe's section as rows to edit. ``null``: the recipe has none. */
export function readTerms(section: unknown): Term[] | null {
  if (!Array.isArray(section)) return null;
  return section.map((e) => {
    const { type, weight, better, args, ...rest } = (typeof e === "string" ? { type: e } : e ?? {}) as Record<string, unknown>;
    return {
      type: String(type ?? ""), weight: String(weight ?? 1), better: better === "lower" ? "lower" : "higher",
      args: args && typeof args === "object" ? Object.entries(args).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join(", ") : "", rest,
    };
  });
}

/** The override that puts the rows into the recipe; what a row's arguments say is read by the server as YAML. */
export function writeTerms(section: Section, terms: Term[]): string {
  const rows = terms.filter((x) => x.type).map((x) => {
    const parts = [`type: ${x.type}`];
    if (section === "metrics") parts.push(`better: ${x.better}`);
    else if (x.weight.trim() !== "" && Number(x.weight) !== 1) parts.push(`weight: ${x.weight.trim()}`);
    if (x.args.trim()) parts.push(`args: {${x.args.trim()}}`);
    for (const [k, v] of Object.entries(x.rest)) parts.push(`${k}: ${JSON.stringify(v)}`);
    return `{${parts.join(", ")}}`;
  });
  return `${section}=${rows.length ? `[${rows.join(", ")}]` : "null"}`;
}

export function OwnTerms({ section, terms, onChange }: { section: Section; terms: Term[]; onChange: (t: Term[]) => void }) {
  const { t } = useTranslation();
  const own = useModules();
  const functions = (own.data?.sources ?? []).flatMap((s) => s.functions ?? []).filter((f) => section === "metrics" || !f.collects);
  if (own.data && !own.data.enabled) return null;
  const set = (i: number, patch: Partial<Term>) => onChange(terms.map((x, k) => (k === i ? { ...x, ...patch } : x)));
  const losses = section === "losses";
  const first = functions.find((f) => f.likely) ?? functions[0];
  const add = () => {
    const row: Term = { type: first?.name ?? "", weight: "1", better: "higher", args: "", rest: {} };
    // the first own loss joins the one the recipe has
    onChange(losses && terms.length === 0 ? [{ ...row, type: "criterion" }, row] : [...terms, row]);
  };
  const option = (f: OwnFunction) => <option key={f.name} value={f.name} title={f.doc}>{f.name}</option>;
  return (
    <fieldset className="m-0 flex min-w-0 flex-col gap-2 border-0 p-0">
      <legend className="mb-1.5 p-0 text-[13px] text-muted">{t(`terms.${section}`)}</legend>
      {terms.map((x, i) => (
        <div key={i} className="flex flex-wrap items-center gap-2">
          <select aria-label={t("terms.function", { n: i + 1 })} className={clsx(compactCls, "min-w-0 flex-[2_1_170px]")} value={x.type} onChange={(e) => set(i, { type: e.target.value })}>
            {losses && <option value="criterion">{t("terms.criterion")}</option>}
            {x.type !== "criterion" && !functions.some((f) => f.name === x.type) && <option value={x.type}>{x.type || "—"}</option>}
            {functions.some((f) => f.likely) && <optgroup label={t("terms.likely")}>{functions.filter((f) => f.likely).map(option)}</optgroup>}
            {functions.some((f) => !f.likely) && <optgroup label={t("terms.other")}>{functions.filter((f) => !f.likely).map(option)}</optgroup>}
          </select>
          {losses
            ? <label className="flex items-center gap-1.5 text-xs text-muted">{t("terms.weight")}<input inputMode="decimal" aria-label={t("terms.weight_n", { n: i + 1 })} className={clsx(compactCls, "w-20")} value={x.weight} onChange={(e) => set(i, { weight: e.target.value })} /></label>
            : (
              <select aria-label={t("terms.better_n", { n: i + 1 })} className={compactCls} value={x.better} onChange={(e) => set(i, { better: e.target.value as Term["better"] })}>
                <option value="higher">{t("terms.higher")}</option>
                <option value="lower">{t("terms.lower")}</option>
              </select>
            )}
          {x.type !== "criterion" && <input aria-label={t("terms.args_n", { n: i + 1 })} placeholder="gamma: 2" title={functions.find((f) => f.name === x.type)?.args.join(", ")} className={clsx(compactCls, "min-w-0 flex-[1_1_110px] font-mono")} value={x.args} onChange={(e) => set(i, { args: e.target.value })} />}
          <button type="button" aria-label={t("terms.remove_n", { n: i + 1 })} title={t("terms.remove_n", { n: i + 1 })} onClick={() => onChange(terms.filter((_, k) => k !== i))} className="h-9 w-8 rounded-lg text-muted hover:bg-hover">×</button>
        </div>
      ))}
      {functions.length > 0
        ? <button type="button" onClick={add} className="self-start rounded-lg border border-line px-2.5 py-1 text-xs hover:bg-hover">+ {t(`terms.add_${section}`)}</button>
        : own.data && losses && <span className="text-xs text-muted">{t("terms.none")} <Link to="/components">{t("own.title")}</Link></span>}
    </fieldset>
  );
}
