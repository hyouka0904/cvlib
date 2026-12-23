// Form fields from a pydantic JSON schema: used by the model editor (component args) and the pipeline
// editor (node params). A field left empty means "use the default"; values are committed on blur / Enter.
import clsx from "clsx";
import { useEffect, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import type { SchemaProp } from "../lib/api";
import { compactCls } from "./ui";

export interface ObjectSchema { properties?: Record<string, SchemaProp>; required?: string[] }

export function propType(p: SchemaProp): { type: string; nullable: boolean; options?: unknown[]; textual: boolean } {
  const alts = p.anyOf ?? [p];
  const nullable = alts.some((a) => a.type === "null");
  const main = alts.find((a) => a.type !== "null") ?? p;
  // takes text and no number or flag: "123" typed there stays text
  const textual = alts.some((a) => a.type === "string") && !alts.some((a) => ["integer", "number", "boolean"].includes(a.type ?? ""));
  return { textual, type: main.enum ? "enum" : main.type ?? "any", nullable, options: main.enum };
}

/** A text box that commits a YAML value (number, list, string) on blur or Enter; empty means the default. */
export function ValueInput({ id, value, placeholder, numeric, textual = false, onCommit }: { id: string; value: unknown; placeholder: string; numeric: boolean; textual?: boolean; onCommit: (v: unknown) => void }) {
  const show = value === undefined ? "" : typeof value === "string" ? value : JSON.stringify(value);
  const [text, setText] = useState(show);
  const [bad, setBad] = useState(false);
  useEffect(() => setText(show), [show]);
  const commit = () => {
    if (text === show) return;
    if (text.trim() === "") { onCommit(undefined); return; }
    let v: unknown = text;
    try {
      v = JSON.parse(text);
    } catch {
      if (numeric) { setBad(true); return; }
    }
    if (textual && (v === null || typeof v !== "object") && typeof v !== "string") v = text;
    if (numeric && typeof v !== "number") { setBad(true); return; }
    setBad(false);
    onCommit(v);
  };
  return <input id={id} value={text} placeholder={placeholder} onChange={(e) => { setText(e.target.value); setBad(false); }} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()}
    className={clsx(compactCls, "h-8 font-mono", bad && "border-red")} aria-invalid={bad} />;
}

/**
 * One row per schema property. ``values`` holds only what was set; ``onChange(key, undefined)`` resets a
 * field to its default. ``custom`` replaces the input of a field (e.g. a file or recipe picker),
 * ``tag`` / ``hint`` add to its label and help line, ``errors`` marks fields with a message.
 */
export function SchemaFields({ schema, values, onChange, idPrefix, custom, tag, hint, errors }: {
  schema: ObjectSchema; values: Record<string, unknown>; onChange: (key: string, value: unknown) => void; idPrefix: string;
  custom?: (key: string, id: string) => ReactNode | null; tag?: (key: string) => ReactNode; hint?: (key: string) => string | null;
  errors?: Record<string, string[]>;
}) {
  const { t } = useTranslation();
  const props = schema.properties ?? {};
  const required = new Set(schema.required ?? []);
  return (
    <div className="flex flex-col gap-2.5">
      {Object.entries(props).map(([k, p]) => {
        const { type, options, textual } = propType(p);
        const has = k in values;
        const v = values[k];
        const id = `${idPrefix}-${k}`;
        const help = [p.default !== undefined && p.default !== null && !has ? `${t("editor.default")} ${JSON.stringify(p.default)}` : null, hint?.(k) ?? null].filter(Boolean).join(" · ");
        const errs = errors?.[k] ?? [];
        const own = custom?.(k, id);
        return (
          <div key={k} className="flex flex-col gap-1">
            <label htmlFor={id} className="flex items-center gap-1.5 text-xs" title={p.description}>
              <span className={clsx("font-mono", has ? "text-text" : "text-muted")}>{k}</span>
              {required.has(k) && <span className="text-red">*</span>}
              {tag?.(k)}
              {has && !required.has(k) && <button type="button" onClick={() => onChange(k, undefined)} className="ml-auto text-[11px] text-muted hover:text-text">{t("editor.reset")}</button>}
            </label>
            {own ?? (type === "boolean" ? (
              <input id={id} type="checkbox" checked={Boolean(has ? v : p.default)} onChange={(e) => onChange(k, e.target.checked)} className="self-start" />
            ) : type === "enum" ? (
              <select id={id} value={has ? String(v) : ""} onChange={(e) => onChange(k, e.target.value === "" ? undefined : options?.find((o) => String(o) === e.target.value))} className={clsx(compactCls, "h-8")}>
                <option value="">{p.default !== undefined ? `(${String(p.default)})` : "—"}</option>
                {options?.map((o) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
              </select>
            ) : (
              <ValueInput id={id} value={has ? v : undefined} placeholder={p.default !== undefined && p.default !== null ? JSON.stringify(p.default) : ""}
                numeric={type === "integer" || type === "number"} textual={textual} onCommit={(nv) => onChange(k, nv)} />
            ))}
            {p.description && <span className="text-[11px] text-muted">{p.description}</span>}
            {help && <span className="text-[11px] text-muted">{help}</span>}
            {errs.map((e, i) => <span key={i} role="alert" className="text-[11px] text-red">{e}</span>)}
          </div>
        );
      })}
    </div>
  );
}
