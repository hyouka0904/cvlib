// "My modules": add, list and remove the user's Python files (cvlib.custom).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { api, type OwnExperiment, type OwnSource } from "../lib/api";
import { shortName, useModules } from "../lib/modules";
import { scenesApi } from "../lib/scenes";
import { Browse } from "./Browse";
import { Button, ErrorBox, compactCls } from "./ui";

export function problemText(p: OwnSource["problems"][number]): string {
  const file = p.file.split(/[\\/]/).at(-1);
  return file ? `${file}${p.line ? `:${p.line}` : ""} ${p.message}` : p.message;
}

/** An own experiment with a button that writes a recipe for it and opens the training dialog. */
function ExperimentRow({ e }: { e: OwnExperiment }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [name, setName] = useState<string | null>(null);
  const scenes = useQuery({ queryKey: ["scenes"], queryFn: scenesApi.list, enabled: !!e.scene && name !== null });
  const [picked, setPicked] = useState("");
  const usable = (scenes.data ?? []).filter((s) => !s.error).sort((a, b) => (b.created ?? 0) - (a.created ?? 0));
  const scene = e.scene ? picked || usable[0]?.name || "" : "";
  const make = useMutation({
    mutationFn: () => api.experimentRecipe(e.name, name!.trim(), scene || undefined),
    onSuccess: async (r) => { setName(null); await qc.invalidateQueries({ queryKey: ["recipes"] }); navigate(`/experiments?new=${encodeURIComponent(r.id)}`); },
  });
  return (
    <li className="flex flex-wrap items-center gap-2 px-1 py-1 text-xs">
      <span className="font-mono font-bold" title={e.doc}>{shortName(e.name)}</span>
      <span className="text-muted">{t("own.experiment")}{Object.keys(e.metrics).length > 0 && ` · ${Object.entries(e.metrics).map(([k, v]) => `${k}${v === "lower" ? " ↓" : ""}`).join(", ")}`}</span>
      {name === null
        ? <button type="button" onClick={() => { setName(shortName(e.name)); make.reset(); }} className="rounded-md border border-line px-2 py-0.5 hover:bg-hover">{t("own.make_recipe")}</button>
        : (
          <form className="flex w-full flex-wrap gap-1.5" onSubmit={(ev) => { ev.preventDefault(); if (name.trim()) make.mutate(); }}>
            <input aria-label={t("own.recipe_name")} value={name} onChange={(ev) => { setName(ev.target.value); make.reset(); }} className={clsx(compactCls, "min-w-0 flex-1 font-mono")} autoFocus spellCheck={false} />
            {e.scene && usable.length > 0 && <select aria-label={t("own.scene")} value={scene} onChange={(ev) => setPicked(ev.target.value)} className={compactCls}>{usable.map((s) => <option key={s.name} value={s.name}>{s.name}</option>)}</select>}
            {e.scene && scenes.data && !usable.length && <p className="m-0 w-full text-gold">{t("own.no_scene")} <Link to="/data">{t("own.add_scene")} →</Link></p>}
            <Button type="submit" disabled={(e.scene && !scene) || !name.trim() || make.isPending}>{t("own.make")}</Button>
            {make.error && <div className="w-full"><ErrorBox error={make.error} /></div>}
          </form>
        )}
    </li>
  );
}

/** ``children`` draws the components of one file. */
export function OwnModules({ children, narrow = false }: { children: (s: OwnSource) => ReactNode; narrow?: boolean }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const own = useModules();
  const [path, setPath] = useState("");
  const [open, setOpen] = useState(false);
  const done = () => qc.invalidateQueries({ queryKey: ["modules"] });
  const add = useMutation({ mutationFn: () => api.addModule(path.trim()), onSuccess: async () => { setPath(""); setOpen(false); await done(); } });
  const remove = useMutation({ mutationFn: api.removeModule, onSuccess: done });
  if (own.data && !own.data.enabled) return <p className="m-0 p-1 text-[11px] text-muted">{t("own.off")}</p>;
  const sources = own.data?.sources ?? [];
  return (
    <section aria-label={t("own.title")} className="mb-3">
      <div className="flex items-center gap-1 px-1 py-1">
        {narrow && <span className="text-[11px] font-bold tracking-wider text-muted uppercase">{t("own.title")}</span>}
        <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} aria-label={t("own.add")} title={t("own.add")} className="ml-auto h-6 w-6 rounded-md text-base leading-none hover:bg-hover">+</button>
        {sources.length > 0 && <button type="button" onClick={() => void own.refetch()} disabled={own.isFetching} aria-label={t("own.reload")} title={t("own.reload")} className="h-6 w-6 rounded-md text-sm leading-none hover:bg-hover disabled:opacity-40">↻</button>}
      </div>
      {open && (
        <form className="mb-2 flex flex-col gap-1.5 rounded-md border border-line p-2" onSubmit={(e) => { e.preventDefault(); if (path.trim()) add.mutate(); }}>
          <label className="text-xs" htmlFor="own-path">{t("own.path")}</label>
          <input id="own-path" value={path} onChange={(e) => { setPath(e.target.value); add.reset(); }} placeholder="/home/me/attention.py" className={clsx(compactCls, "w-full font-mono")} autoFocus spellCheck={false} />
          <div className="flex gap-1.5"><Browse kind="python" orFolder value={path} onPick={(p) => { setPath(p); add.reset(); }} /></div>
          <span className="text-[11px] text-muted">{t("own.path_hint")}</span>
          {add.error && <ErrorBox error={add.error} />}
          <Button type="submit" disabled={!path.trim() || add.isPending}>{add.isPending ? t("own.adding") : t("own.add_do")}</Button>
        </form>
      )}
      {own.error && <ErrorBox error={own.error} />}
      {own.isLoading && <p className="m-0 px-1 text-[11px] text-muted">{t("common.loading")}</p>}
      {own.data && sources.length === 0 && !open && <p className="m-0 px-1 text-[11px] text-muted">{t("own.none")}</p>}
      {sources.map((s) => (
        <div key={s.name} className="mb-1">
          <div className="flex items-center gap-1 px-1 text-[11px] text-muted" title={s.path}>
            <span className="truncate font-mono">{narrow ? s.name : s.path}</span>
            <button type="button" onClick={() => { if (window.confirm(t("own.remove_sure", { name: s.name }))) remove.mutate(s.name); }} aria-label={t("own.remove", { name: s.name })} title={t("own.remove", { name: s.name })} className="ml-auto h-5 w-5 shrink-0 rounded hover:bg-hover">×</button>
          </div>
          {s.problems.map((p, i) => <p key={i} role="alert" className="m-0 px-1 py-0.5 text-[11px] break-words text-red">{problemText(p)}</p>)}
          {(s.experiments?.length ?? 0) > 0 && <ul className="m-0 list-none p-0" aria-label={t("own.experiments")}>{s.experiments!.map((e) => <ExperimentRow key={e.name} e={e} />)}</ul>}
          {!narrow && (s.functions ?? []).some((f) => f.likely) && (
            <p className="m-0 px-1 py-1 text-xs text-muted">{t("own.functions")} <span className="font-mono">{s.functions!.filter((f) => f.likely).map((f) => shortName(f.name)).join(", ")}</span></p>
          )}
          {s.components.length === 0 && s.problems.length === 0 && !s.experiments?.length && !s.functions?.length && <p className="m-0 px-1 text-[11px] text-muted">{t("own.empty")}</p>}
          {children(s)}
        </div>
      ))}
      {remove.error && <ErrorBox error={remove.error} />}
    </section>
  );
}
