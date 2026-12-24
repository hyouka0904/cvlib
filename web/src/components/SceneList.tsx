// The scenes of the data page, and the dialog that makes one.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { scenesApi } from "../lib/scenes";
import { Browse } from "./Browse";
import { Modal } from "./Modal";
import { Button, Card, Empty, ErrorBox, Field, inputCls } from "./ui";

export function SceneList() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const rows = useQuery({ queryKey: ["scenes"], queryFn: scenesApi.list });
  const practice = useMutation({ mutationFn: scenesApi.practice, onSuccess: (s) => { void qc.invalidateQueries({ queryKey: ["scenes"] }); navigate(`/scenes/${encodeURIComponent(s.name)}`); } });
  return (
    <Card title={t("scene.list")} extra={<span className="flex gap-2"><Link to="/3d" className="self-center text-sm">{t("three.open")}</Link><Button onClick={() => setOpen(true)}>{t("scene.add")}</Button></span>}>
      <p className="mt-0 text-xs text-muted">{t("scene.hint")}</p>
      {rows.error ? <ErrorBox error={rows.error} onRetry={() => rows.refetch()} /> : rows.data && !rows.data.length ? (
        <Empty><div className="mb-3">{t("scene.none")}</div><Button disabled={practice.isPending} onClick={() => practice.mutate()}>{practice.isPending ? t("scene.making") : t("scene.practice")}</Button></Empty>
      ) : (
        <ul className="m-0 flex list-none flex-col gap-1 p-0" aria-label={t("scene.list")}>
          {rows.data?.map((s) => (
            <li key={s.name}>
              <Link to={`/scenes/${encodeURIComponent(s.name)}`} className="flex min-h-10 flex-wrap items-center gap-x-4 rounded-lg px-3 text-sm text-text no-underline hover:bg-hover">
                {s.name}
                {s.error ? <span className="text-red">{s.error}</span> : <span className="text-xs text-muted">{t("scene.counts", { views: s.views, train: s.train, test: s.test })}{s.snapshots.length > 0 && ` · ${t("scene.n_snapshots", { n: s.snapshots.length })}`}</span>}
                <span className="ml-auto text-xs text-accent">{t("data.open")} →</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
      {practice.error && <div className="mt-3"><ErrorBox error={practice.error} /></div>}
      {open && <SceneDialog onClose={() => setOpen(false)} />}
    </Card>
  );
}

function SceneDialog({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [known, setKnown] = useState(true);
  const [f, setF] = useState({ source: "", name: "", images: "", every: "", unit: "", copy: false, frames: "150", matching: "auto", one: "" });
  const set = (change: Partial<typeof f>) => { setF((old) => ({ ...old, ...change })); add.reset(); };
  const colmap = useQuery({ queryKey: ["colmap"], queryFn: scenesApi.colmap, enabled: !known, staleTime: 0 });
  const add = useMutation({
    mutationFn: async (): Promise<string> => {
      const every = f.every === "" ? undefined : Number(f.every);
      if (known) {
        const s = await scenesApi.add({ source: f.source.trim(), name: f.name.trim(), images: f.images.trim(), every, copy_photos: f.copy, unit: f.unit.trim() });
        void qc.invalidateQueries({ queryKey: ["scenes"] });
        return `/scenes/${encodeURIComponent(s.name)}`;
      }
      const job = await scenesApi.estimate({ source: f.source.trim(), name: f.name.trim(), every, unit: f.unit.trim(), frames: Number(f.frames), matching: f.matching, ...(f.one ? { one_camera: f.one === "yes" } : {}) });
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      return `/experiments/${job.id}`;
    },
    onSuccess: (to) => { onClose(); navigate(to); },
  });
  const missing = !known && colmap.data?.available === false;
  const tab = (v: boolean, text: string) => (
    <button type="button" role="radio" aria-checked={v === known} onClick={() => { setKnown(v); add.reset(); }} className={clsx("min-h-9 flex-1 rounded-lg px-2 text-sm", v === known ? "bg-panel text-text shadow" : "text-muted")}>{text}</button>
  );
  const path = (id: string, key: "source" | "images", label: string, hint: string, folder: boolean) => (
    <Field label={label} hint={hint} htmlFor={id}>
      <div className="flex gap-2"><input id={id} className={clsx(inputCls, "min-w-0 font-mono")} spellCheck={false} value={f[key]} onChange={(e) => set({ [key]: e.target.value })} />
        <Browse kind={folder ? "folder" : "video"} orFolder value={f[key]} onPick={(p) => set({ [key]: p })} className="h-10" /></div>
    </Field>
  );
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose(); }} title={t("scene.add")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); add.mutate(); }}>
        <div role="radiogroup" aria-label={t("scene.cameras")} className="flex gap-1 rounded-[10px] bg-inner p-1">{tab(true, t("scene.known"))}{tab(false, t("scene.unknown"))}</div>
        {missing && <p role="alert" className="m-0 rounded-lg bg-inner p-3 text-sm">{t("scene.no_colmap")} <span className="text-muted">{colmap.data?.how}</span></p>}
        {path("sc-source", "source", t(known ? "scene.source" : "scene.photos"), t(known ? "scene.source_hint" : "scene.photos_hint"), known)}
        <Field label={t("scene.name")} htmlFor="sc-name" hint={t("scene.name_hint")}><input id="sc-name" className={inputCls} value={f.name} onChange={(e) => set({ name: e.target.value })} /></Field>
        <Field label={t("scene.every")} htmlFor="sc-every" hint={t(known ? "scene.every_hint" : "scene.every_hint_new")}><input id="sc-every" type="number" min={0} className={inputCls} value={f.every} placeholder="8" onChange={(e) => set({ every: e.target.value })} /></Field>
        <details>
          <summary className="cursor-pointer text-sm text-muted">{t("ext.more")}</summary>
          <div className="mt-3 flex flex-col gap-4">
            <Field label={t("scene.unit")} htmlFor="sc-unit" hint={t("scene.unit_hint")}><input id="sc-unit" maxLength={20} className={inputCls} value={f.unit} placeholder="m" onChange={(e) => set({ unit: e.target.value })} /></Field>
            {known ? (
              <>
                {path("sc-images", "images", t("scene.images"), t("scene.images_hint"), true)}
                <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.copy} onChange={(e) => set({ copy: e.target.checked })} />{t("scene.copy")}</label>
              </>
            ) : (
              <>
                <Field label={t("scene.frames")} htmlFor="sc-frames"><input id="sc-frames" type="number" min={3} max={5000} required className={inputCls} value={f.frames} onChange={(e) => set({ frames: e.target.value })} /></Field>
                <Field label={t("scene.matching")} htmlFor="sc-matching"><select id="sc-matching" className={inputCls} value={f.matching} onChange={(e) => set({ matching: e.target.value })}>{["auto", "exhaustive", "sequential"].map((m) => <option key={m} value={m}>{t(`scene.match_${m}`)}</option>)}</select></Field>
                <Field label={t("scene.one")} htmlFor="sc-one"><select id="sc-one" className={inputCls} value={f.one} onChange={(e) => set({ one: e.target.value })}><option value="">{t("scene.one_auto")}</option><option value="yes">{t("scene.one_yes")}</option><option value="no">{t("scene.one_no")}</option></select></Field>
              </>
            )}
          </div>
        </details>
        {add.error && <ErrorBox error={add.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={!f.source.trim() || add.isPending || missing}>{add.isPending ? t("scene.reading") : t(known ? "scene.import" : "scene.queue")}</Button></div>
      </form>
    </Modal>
  );
}
