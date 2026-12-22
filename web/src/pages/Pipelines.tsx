// Saved pipelines and templates; recent pipeline runs.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { Modal } from "../components/Modal";
import { Button, Card, Empty, ErrorBox, Field, Loading, PageHeader, StatusBadge, Tag, inputCls } from "../components/ui";
import { api, pipelines, type PipelineFile } from "../lib/api";
import { fmtTime } from "../lib/format";
import { parseSpec } from "../lib/pipeline";

const NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

export function Pipelines() {
  const { t, i18n } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const list = useQuery({ queryKey: ["pipelines"], queryFn: pipelines.list });
  const templates = useQuery({ queryKey: ["pipeline-templates"], queryFn: pipelines.templates, staleTime: Infinity });
  const runs = useQuery({ queryKey: ["jobs", "pipeline-runs"], queryFn: () => api.jobs({ limit: 100 }) });
  const [copyOf, setCopyOf] = useState<PipelineFile | null>(null);
  const [error, setError] = useState<unknown>(null);
  const file = useRef<HTMLInputElement>(null);
  const refresh = () => void qc.invalidateQueries({ queryKey: ["pipelines"] });
  const remove = useMutation({ mutationFn: pipelines.remove, onSuccess: refresh, onError: setError });

  const importFile = async (f: File) => {
    setError(null);
    try {
      const text = await f.text();
      parseSpec(text); // a readable message before the server's
      const base = f.name.replace(/\.(ya?ml)$/i, "").replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[._-]+/, "") || "imported";
      const names = new Set((list.data ?? []).map((p) => p.name));
      let name = base;
      for (let i = 2; names.has(name); i++) name = `${base}-${i}`;
      await pipelines.save(name, { yaml: text, overwrite: false });
      refresh();
      navigate(`/pipelines/edit/${encodeURIComponent(name)}`);
    } catch (e) {
      setError(e);
    }
  };
  const pipelineRuns = (runs.data?.jobs ?? []).filter((j) => j.kind === "pipeline").slice(0, 12);

  return (
    <>
      <PageHeader title={t("pipe.title")} subtitle={t("pipe.subtitle")}>
        <input ref={file} type="file" accept=".yaml,.yml" className="hidden" aria-label={t("pipe.import")}
          onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void importFile(f); }} />
        <Button onClick={() => file.current?.click()}>{t("pipe.import")}</Button>
        <Link to="/pipelines/edit/new" className="inline-flex h-10 items-center rounded-[10px] bg-accent px-4 text-sm font-bold text-accent-ink no-underline hover:bg-accent-hi">{t("pipe.new")}</Link>
      </PageHeader>
      {error != null && <ErrorBox error={error} />}
      <Card title={t("pipe.templates")} tour="pipe-templates">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {(templates.data ?? []).map((tp) => (
            <Link key={tp.name} to={`/pipelines/edit/new?template=${tp.name}`} className="flex flex-col gap-2 rounded-xl border border-line bg-inner p-3 text-text no-underline hover:border-accent">
              <span className="font-medium">{t(`pipe.tpl_${tp.name}`, { defaultValue: tp.name })}</span>
              <span className="text-xs text-muted">{tp.description}</span>
            </Link>
          ))}
        </div>
      </Card>
      <Card title={t("pipe.saved")}>
        {list.isLoading && <Loading />}
        {list.error && <ErrorBox error={list.error} />}
        {list.data && !list.data.length && <Empty>{t("pipe.none")}</Empty>}
        {!!list.data?.length && (
          <ul className="m-0 flex list-none flex-col divide-y divide-line p-0">
            {list.data.map((p) => (
              <li key={p.name} className="flex flex-wrap items-center gap-3 py-2.5">
                <Link to={`/pipelines/edit/${encodeURIComponent(p.name)}`} className="font-medium">{p.name}</Link>
                {p.error ? <Tag tone="red">{t("pipe.unreadable")}</Tag> : (
                  <span className="flex flex-wrap gap-1">{Object.values(p.nodes ?? {}).map((ty, i) => <Tag key={i}>{t(`pnode.${ty}`, { defaultValue: ty })}</Tag>)}</span>
                )}
                <span className="ml-auto text-xs text-muted">{fmtTime(p.modified, i18n.language)}</span>
                <a href={pipelines.exportUrl(p.name)} download className="text-sm">{t("pipe.export")}</a>
                <button type="button" className="text-sm text-muted hover:text-text" onClick={() => setCopyOf(p)}>{t("pipe.duplicate")}</button>
                <button type="button" className="text-sm text-red" onClick={() => { if (window.confirm(t("pipe.delete_confirm", { name: p.name }))) remove.mutate(p.name); }}>{t("pipe.delete")}</button>
              </li>
            ))}
          </ul>
        )}
      </Card>
      <Card title={t("pipe.runs")}>
        {!pipelineRuns.length ? <Empty>{t("pipe.no_runs")}</Empty> : (
          <ul className="m-0 flex list-none flex-col divide-y divide-line p-0">
            {pipelineRuns.map((j) => (
              <li key={j.id} className="flex items-center gap-3 py-2">
                <StatusBadge status={j.status} />
                <Link to={`/tracking/${j.id}`} className="font-medium">#{j.id} {j.name}</Link>
                {j.sweep_id != null && <Tag tone="blue">{t("pipe.sweep")} {j.sweep_id}</Tag>}
                <span className="ml-auto text-xs text-muted">{fmtTime(j.created_at, i18n.language)}</span>
              </li>
            ))}
          </ul>
        )}
      </Card>
      <DuplicateDialog key={copyOf?.name ?? ""} of={copyOf} onClose={() => setCopyOf(null)} onDone={(n) => { refresh(); navigate(`/pipelines/edit/${encodeURIComponent(n)}`); }} />
    </>
  );
}

function DuplicateDialog({ of, onClose, onDone }: { of: PipelineFile | null; onClose: () => void; onDone: (name: string) => void }) {
  const { t } = useTranslation();
  const [name, setName] = useState("");
  const run = useMutation({ mutationFn: () => pipelines.duplicate(of!.name, name), onSuccess: (r) => { onClose(); onDone(r.name); } });
  return (
    <Modal open={!!of} onOpenChange={(o) => { if (!o) { run.reset(); setName(""); onClose(); } }} title={t("pipe.duplicate")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (NAME.test(name)) run.mutate(); }}>
        <Field label={t("pipe.name")} htmlFor="dup-name" hint={t("pipe.name_hint")}>
          <input id="dup-name" autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder={`${of?.name ?? ""}-copy`} className={inputCls} />
        </Field>
        {run.error && <ErrorBox error={run.error} />}
        <div className="flex justify-end gap-2"><Button type="button" onClick={onClose}>{t("common.cancel")}</Button><Button type="submit" variant="primary" disabled={!NAME.test(name)}>{t("pipe.duplicate")}</Button></div>
      </form>
    </Modal>
  );
}
