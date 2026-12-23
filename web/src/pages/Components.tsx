import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { OwnModules } from "../components/OwnModules";
import { Card, ErrorBox, GROUP_TONE, Loading, PageHeader, Tag, compactCls } from "../components/ui";
import { api, type SchemaProp } from "../lib/api";
import { shortName } from "../lib/modules";

function typeOf(p: SchemaProp): string {
  if (p.enum) return p.enum.map(String).join(" | ");
  if (p.anyOf) return p.anyOf.map(typeOf).join(" | ");
  if (p.type === "array") return `${p.items ? typeOf(p.items) : "any"}[]`;
  return p.type ?? "any";
}

export function Components() {
  const { t } = useTranslation();
  const comps = useQuery({ queryKey: ["components"], queryFn: api.components });
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("");
  const cats = useMemo(() => [...new Set((comps.data ?? []).map((c) => c.category || "other"))].sort(), [comps.data]);
  const shown = (comps.data ?? []).filter((c) => (!cat || (c.category || "other") === cat) && `${c.name} ${c.doc}`.toLowerCase().includes(q.toLowerCase()));
  return (
    <>
      <PageHeader title={t("comp.title")}>
        <input aria-label={t("comp.search")} placeholder={t("comp.search")} className={`${compactCls} w-60`} value={q} onChange={(e) => setQ(e.target.value)} />
        <select aria-label={t("models.type")} className={compactCls} value={cat} onChange={(e) => setCat(e.target.value)}>
          <option value="">{t("common.all")}</option>
          {cats.map((c) => <option key={c} value={c}>{t(`group.${c}`, { defaultValue: c })}</option>)}
        </select>
      </PageHeader>
      {comps.isLoading && <Loading />}
      {comps.error && <ErrorBox error={comps.error} />}
      <Card title={t("own.title")} className="mb-4">
        <p className="mt-0 mb-2 text-sm text-muted">{t("own.intro")}</p>
        <OwnModules>
          {(s) => (
            <ul className="m-0 mb-2 list-none p-0">
              {s.components.map((c) => (
                <li key={c.name} className="flex flex-wrap items-baseline gap-2 px-1 py-1 text-xs">
                  <span className="font-mono font-bold">{shortName(c.name)}</span>
                  <span className="font-mono text-muted">({Object.entries(c.args_schema.properties ?? {}).map(([n, p]) => (n === c.auto ? `[${n}]` : p.default === undefined ? n : `${n}=${JSON.stringify(p.default)}`)).join(", ")})</span>
                  {c.unusable && <span className="text-red">{c.unusable}</span>}
                  {c.doc && <span className="w-full text-muted">{c.doc}</span>}
                </li>
              ))}
            </ul>
          )}
        </OwnModules>
      </Card>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {shown.map((c) => {
          const props = Object.entries(c.args_schema.properties ?? {});
          const required = new Set(c.args_schema.required ?? []);
          return (
            <Card key={c.name} title={<span className="flex items-center gap-2"><Tag tone={GROUP_TONE[c.category] ?? "muted"}>{t(`group.${c.category || "other"}`, { defaultValue: c.category })}</Tag>{c.name}</span>}
              extra={<span className="text-xs text-muted">{t("overview.ports", { in: c.ports_in === "*" ? t("comp.any") : c.ports_in, out: c.ports_out })}</span>}>
              {c.doc && <p className="mt-0 mb-3 text-sm text-muted">{c.doc}</p>}
              {c.uses_targets && <div className="mb-2"><Tag tone="gold">{t("comp.targets")}</Tag></div>}
              {props.length > 0 && (
                <table className="w-full border-separate border-spacing-0 text-xs">
                  <tbody>
                    {props.map(([name, p]) => (
                      <tr key={name}>
                        <th scope="row" className="border-b border-line py-1.5 pr-3 text-left font-mono font-normal">{name}</th>
                        <td className="border-b border-line py-1.5 pr-3 font-mono text-muted">{typeOf(p)}</td>
                        <td className="border-b border-line py-1.5 pr-3 font-mono">{required.has(name) ? <span className="text-gold">{t("comp.required")}</span> : JSON.stringify(p.default)}</td>
                        <td className="border-b border-line py-1.5 text-muted">{c.scaled[name] ? t(c.scaled[name] === "width" ? "comp.width" : "comp.depth") : ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </Card>
          );
        })}
      </div>
    </>
  );
}
