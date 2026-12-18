import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useParams } from "react-router-dom";

import { Button, Card, ErrorBox, GROUP_TONE, Loading, PageHeader, Tag, compactCls } from "../components/ui";
import { api, type Shape } from "../lib/api";
import { fmtParams } from "../lib/format";

const shape = (s: Shape) => (s.kind === "feature" ? `C${s.channels} /${s.stride}` : s.kind);

export function Models() {
  const { t } = useTranslation();
  const graphs = useQuery({ queryKey: ["graphs"], queryFn: api.graphs });
  const [task, setTask] = useState("");
  const tasks = [...new Set((graphs.data ?? []).map((g) => g.task ?? "detect"))];
  const shown = (graphs.data ?? []).filter((g) => !task || (g.task ?? "detect") === task);
  return (
    <>
      <PageHeader title={t("models.title")} subtitle={t("models.editor_soon")}>
        {tasks.length > 1 && (
          <label className="flex items-center gap-2 text-sm text-muted">{t("models.task_filter")}
            <select aria-label={t("models.task_filter")} className={compactCls} value={task} onChange={(e) => setTask(e.target.value)}>
              <option value="">{t("task.all")}</option>
              {tasks.map((k) => <option key={k} value={k}>{t(`task.${k}`, { defaultValue: k })}</option>)}
            </select>
          </label>
        )}
      </PageHeader>
      {graphs.isLoading && <Loading />}
      {graphs.error && <ErrorBox error={graphs.error} />}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {shown.map((g) => (
          <Link key={g.id} to={`/models/${g.id}`} className="flex flex-col gap-2.5 rounded-xl border border-line bg-panel p-4 text-text hover:border-line2">
            <div className="flex items-baseline gap-2"><span className="font-medium">{g.name}</span><span className="ml-auto text-xs text-muted">{t("models.nodes", { n: g.nodes ?? 0 })}</span></div>
            <div><Tag tone={(g.task ?? "detect") === "detect" ? "muted" : "accent"}>{t(`task.${g.task ?? "detect"}`, { defaultValue: g.task })}</Tag></div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(g.groups ?? {}).map(([k, n]) => <Tag key={k} tone={GROUP_TONE[k] ?? "muted"}>{t(`group.${k}`, { defaultValue: k })} {n}</Tag>)}
            </div>
            {!!g.scales?.length && <div className="text-xs text-muted">{t("models.scales")}: {g.scales.join(" / ")}</div>}
          </Link>
        ))}
      </div>
    </>
  );
}

export function ModelDetail() {
  const { t } = useTranslation();
  const id = useParams()["*"] ?? "";
  const list = useQuery({ queryKey: ["graphs"], queryFn: api.graphs });
  const scales = list.data?.find((g) => g.id === id)?.scales ?? [];
  const [scale, setScale] = useState<string>("");
  const [withParams, setWithParams] = useState(false);
  const chosen = scale || (scales.includes("s") ? "s" : scales[0] ?? "");
  const g = useQuery({ queryKey: ["graph", id, chosen, withParams], queryFn: () => api.graph(id, chosen || null, withParams) });
  const info = g.data;
  return (
    <>
      <div className="text-sm"><Link to="/models">← {t("models.title")}</Link></div>
      <PageHeader title={info?.name ?? id} subtitle={id}>
        {scales.length > 0 && (
          <span className="flex items-center gap-2 text-sm"><label htmlFor="md-scale" className="text-muted">{t("models.scale")}</label>
            <select id="md-scale" className={compactCls} value={chosen} onChange={(e) => setScale(e.target.value)}>{scales.map((s) => <option key={s}>{s}</option>)}</select></span>
        )}
        {!withParams && <Button onClick={() => setWithParams(true)}>{t("models.count_params")}</Button>}
        <Link to={`/editor?graph=${encodeURIComponent(id)}`} className="inline-flex h-10 items-center rounded-[10px] bg-accent px-4 text-sm font-bold text-accent-ink no-underline hover:bg-accent-hi">{t("editor.open")}</Link>
      </PageHeader>
      {g.isLoading && <Loading />}
      {g.error && <ErrorBox error={g.error} />}
      {info && !info.valid && (
        <Card title={t("models.issues")}><ul className="m-0 pl-5 text-sm text-red">{info.issues.map((i, k) => <li key={k}>{i.node ? <code>[{i.node}]</code> : null} {i.message}</li>)}</ul></Card>
      )}
      {info && (
        <Card title={info.valid ? t("models.valid") : t("models.issues")} extra={info.total_params != null && <span className="num">{t("models.total")}: {fmtParams(info.total_params)}</span>}>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] border-separate border-spacing-0 text-sm">
              <thead><tr className="text-left text-xs tracking-wider text-muted">
                {[t("models.node"), t("models.type"), t("models.inputs"), t("models.out"), t("models.args"), t("models.params")].map((h) => <th key={h} scope="col" className="border-b border-line px-2 py-2.5 font-medium">{h}</th>)}
              </tr></thead>
              <tbody>
                {info.nodes.map((n) => (
                  <tr key={n.id}>
                    <th scope="row" className="border-b border-line px-2 py-2 text-left font-medium"><div className="flex items-center gap-2">{n.group && <Tag tone={GROUP_TONE[n.group] ?? "muted"}>{t(`group.${n.group}`, { defaultValue: n.group })}</Tag>}<code>{n.id}</code></div></th>
                    <td className="border-b border-line px-2 py-2">{n.type}</td>
                    <td className="border-b border-line px-2 py-2 text-xs text-muted">{n.inputs.join(", ")}</td>
                    <td className="num border-b border-line px-2 py-2 text-xs">{n.out_shapes?.map(shape).join(", ") ?? "—"}</td>
                    <td className="max-w-80 border-b border-line px-2 py-2 font-mono text-xs text-muted">
                      {Object.entries(n.resolved_args ?? n.args).filter(([, v]) => v !== null && typeof v !== "object").map(([k, v]) => `${k}=${String(v)}`).join("  ")}
                    </td>
                    <td className="num border-b border-line px-2 py-2">{n.params != null ? fmtParams(n.params) : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
