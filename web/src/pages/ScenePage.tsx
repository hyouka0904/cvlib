// A scene: its cameras in space, whether they fit the photos, and which photos are for the test.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useParams } from "react-router-dom";

import { Browse } from "../components/Browse";
import { Modal } from "../components/Modal";
import { Shape3D } from "../components/Shape3D";
import { Button, Card, ErrorBox, Field, Loading, PageHeader, Tag, compactCls, inputCls } from "../components/ui";
import { scenesApi, type Scene, type SceneView, type Split } from "../lib/scenes";

const TONE = { train: "blue", test: "gold", unused: "muted" } as const;
const SPLITS: Split[] = ["train", "test", "unused"];

export function ScenePage() {
  const { t } = useTranslation();
  const name = useParams().name ?? "";
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [snapshot, setSnapshot] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const [through, setThrough] = useState<{ view: SceneView } | null>(null);
  const [overlay, setOverlay] = useState(true);
  const [surface, setSurface] = useState(false);
  const [every, setEvery] = useState("8");
  const [exporting, setExporting] = useState(false);
  const [removing, setRemoving] = useState(false);
  const q = useQuery({ queryKey: ["scene", name, snapshot], queryFn: () => scenesApi.get(name, snapshot || undefined), placeholderData: (p) => (p?.name === name ? p : undefined) });
  const s = q.data;
  const check = useQuery({ queryKey: ["scene-check", name, snapshot], queryFn: () => scenesApi.check(name, snapshot || undefined), enabled: !!s, staleTime: Infinity, retry: false });
  const changed = (d: Scene) => { qc.setQueryData(["scene", name, ""], d); void qc.invalidateQueries({ queryKey: ["scenes"] }); };
  const split = useMutation({ mutationFn: (body: Parameters<typeof scenesApi.split>[1]) => scenesApi.split(name, body), onSuccess: changed });
  const freeze = useMutation({
    mutationFn: () => scenesApi.snapshot(name),
    onSuccess: async (d) => { await qc.invalidateQueries({ queryKey: ["scene", name] }); void qc.invalidateQueries({ queryKey: ["scenes"] }); setSnapshot(d.snapshots.find((x) => x.hash === d.hash)?.name ?? ""); },
  });
  const remove = useMutation({ mutationFn: () => scenesApi.remove(name), onSuccess: () => { void qc.invalidateQueries({ queryKey: ["scenes"] }); navigate("/data"); } });
  if (q.error) return <ErrorBox error={q.error} onRetry={() => q.refetch()} />;
  if (!s) return <Loading />;
  const view = s.views.find((v) => v.name === picked) ?? s.views[0];
  const frozen = snapshot !== "";
  const put = (v: SceneView, to: Split) => {
    const of = (k: Split) => s.views.filter((x) => (x.name === v.name ? to : x.split) === k).map((x) => x.name);
    split.mutate({ test: of("test"), unused: of("unused") });
  };
  const c = check.data;
  return (
    <>
      <PageHeader title={s.name} subtitle={`${t("scene.counts", { views: s.views.length, train: s.train, test: s.test })} · ${t("scene.n_points", { n: s.points.toLocaleString() })}${s.unit ? ` · ${t("scene.unit")}: ${s.unit}` : ""}`}>
        <select aria-label={t("scene.version")} className={compactCls} value={snapshot} onChange={(e) => setSnapshot(e.target.value)}>
          <option value="">{t("scene.now")}</option>
          {s.snapshots.map((x) => <option key={x.name} value={x.name}>{t("scene.snapshot", { name: x.name, train: x.train, test: x.test })}</option>)}
        </select>
        <Button onClick={() => setExporting(true)}>{t("scene.export")}</Button>
        {!frozen && <Button variant="primary" disabled={!s.test || freeze.isPending} onClick={() => freeze.mutate()}>{freeze.isPending ? t("scene.freezing") : t("scene.freeze")}</Button>}
      </PageHeader>
      {[freeze.error, split.error, remove.error].filter(Boolean).map((e, i) => <div key={i} className="mb-4"><ErrorBox error={e} /></div>)}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[3fr_2fr]">
        <Card title={t("scene.space")} extra={<span className="flex gap-1.5">{SPLITS.filter((k) => s[k]).map((k) => <span key={k} className="inline-flex items-center gap-1 text-xs text-muted"><span aria-hidden className="h-0.5 w-4" style={{ background: { train: "#3987e5", test: "#d95926", unused: "#898781" }[k] }} />{t(`scene.${k}`)}</span>)}</span>}>
          <Shape3D key={name} scene={s} snapshot={snapshot || undefined} sources={surface && s.mesh ? [{ path: s.mesh }] : undefined} selected={view.name} through={through} onPick={setPicked} className="h-[60vh]" />
          {s.mesh && <label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={surface} onChange={(e) => setSurface(e.target.checked)} />{t("scene.surface")}</label>}
        </Card>
        <Card title={view.name} extra={<Tag tone={TONE[view.split]}>{t(`scene.${view.split}`)}</Tag>}>
          <img src={scenesApi.photo(name, view.name, { points: overlay, size: 1000, snapshot: snapshot || undefined })} alt={view.name} className="block max-h-[45vh] w-full rounded-lg object-contain" />
          <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
            <label className="flex items-center gap-2"><input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} />{t("scene.overlay")}</label>
            <Button onClick={() => setThrough({ view })}>{t("scene.stand")}</Button>
            <label className="flex items-center gap-2">{t("scene.use")}
              <select className={compactCls} disabled={frozen || split.isPending} value={view.split} onChange={(e) => put(view, e.target.value as Split)}>{SPLITS.map((k) => <option key={k} value={k}>{t(`scene.${k}`)}</option>)}</select>
            </label>
          </div>
          <p className="mb-0 text-xs text-muted">{t("scene.overlay_hint")}</p>
        </Card>
        <Card title={t("scene.check")} extra={<Button disabled={check.isFetching} onClick={() => check.refetch()}>{t("scene.again")}</Button>}>
          {check.isFetching ? <p className="m-0 text-sm text-muted">{t("scene.checking")}</p> : check.error ? <ErrorBox error={check.error} /> : c && (
            <div data-testid="scene-check" role={c.verdict === "bad" ? "alert" : "status"}>
              <Tag tone={c.verdict === "ok" ? "accent" : c.verdict === "bad" ? "red" : "gold"}>{t(`scene.verdict_${c.verdict}`)}</Tag> {c.verdict !== "ok" && <span className="text-sm">{c.text}</span>}
              {c.advice.length > 0 && <ul className="mb-0 pl-5 text-sm">{c.advice.map((a) => <li key={a}>{a}</li>)}</ul>}
            </div>
          )}
          {s.notes.length > 0 && <ul className="mb-0 pl-5 text-xs text-muted">{s.notes.map((n) => <li key={n}>{n}</li>)}</ul>}
        </Card>
        <Card title={t("scene.views")}>
          {!frozen && (
            <form className="mb-3 flex flex-wrap items-center gap-2 text-sm" onSubmit={(e) => { e.preventDefault(); split.mutate({ every: Number(every), unused: s.views.filter((v) => v.split === "unused").map((v) => v.name) }); }}>
              <label className="flex items-center gap-2">{t("scene.every_n")}<input type="number" min={0} required value={every} onChange={(e) => setEvery(e.target.value)} className={`${compactCls} w-20`} /></label>
              <Button type="submit" disabled={split.isPending}>{t("scene.apply")}</Button>
              <span className="text-xs text-muted">{t("scene.never")}</span>
            </form>
          )}
          <ul className="m-0 grid max-h-72 list-none grid-cols-1 gap-0.5 overflow-y-auto p-0 sm:grid-cols-2" aria-label={t("scene.views")}>
            {s.views.map((v) => (
              <li key={v.name}><button type="button" aria-pressed={v.name === view.name} onClick={() => setPicked(v.name)} className={`flex min-h-9 w-full items-center gap-2 rounded-md px-2 text-left text-sm hover:bg-hover ${v.name === view.name ? "bg-hover" : ""}`}>
                <span className="min-w-0 flex-1 truncate">{v.name}</span><Tag tone={TONE[v.split]}>{t(`scene.${v.split}`)}</Tag></button></li>
            ))}
          </ul>
        </Card>
      </div>
      <p className="mt-5 mb-0 text-sm" data-testid="scene-next">{t(s.snapshots.length ? "scene.next" : "scene.next_freeze")} <Link to="/components">{t("scene.next_train")} →</Link> <Link to="/compare?external=novel_view" className="ml-3">{t("scene.next_score")} →</Link></p>
      <p className="mt-5 text-xs break-all text-muted">{s.source} · <span className="font-mono">{s.file}</span> · <button type="button" className="text-red underline" onClick={() => setRemoving(true)}>{t("scene.remove")}</button></p>
      {exporting && <ExportDialog name={name} snapshot={snapshot || null} onClose={() => setExporting(false)} />}
      <Modal open={removing} onOpenChange={setRemoving} title={t("scene.remove")}>
        <p className="mt-0 text-sm">{t("scene.remove_hint", { name })}</p>
        <div className="flex justify-end gap-2"><Button variant="ghost" onClick={() => setRemoving(false)}>{t("common.cancel")}</Button><Button variant="danger" disabled={remove.isPending} onClick={() => remove.mutate()}>{t("scene.remove")}</Button></div>
      </Modal>
    </>
  );
}

function ExportDialog({ name, snapshot, onClose }: { name: string; snapshot: string | null; onClose: () => void }) {
  const { t } = useTranslation();
  const [out, setOut] = useState("");
  const [format, setFormat] = useState("colmap");
  const [undistort, setUndistort] = useState(false);
  const go = useMutation({ mutationFn: () => scenesApi.exportTo(name, { out: out.trim(), format, undistort, snapshot }) });
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose(); }} title={t("scene.export")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); go.mutate(); }}>
        <Field label={t("scene.out")} hint={t("scene.out_hint")} htmlFor="ex-out"><div className="flex gap-2"><input id="ex-out" required className={`${inputCls} min-w-0 font-mono`} value={out} onChange={(e) => setOut(e.target.value)} /><Browse kind="folder" value={out} onPick={(p) => setOut(`${p}/${name}`)} className="h-10" /></div></Field>
        <Field label={t("ext.format")} htmlFor="ex-kind"><select id="ex-kind" className={inputCls} value={format} onChange={(e) => setFormat(e.target.value)}><option value="colmap">{t("scene.as_colmap")}</option><option value="transforms">{t("scene.as_transforms")}</option></select></Field>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={undistort} onChange={(e) => setUndistort(e.target.checked)} />{t("scene.undistort")}</label>
        {go.error && <ErrorBox error={go.error} />}
        {go.data && <p role="status" className="m-0 text-sm text-accent">{t("scene.written", { path: go.data.path })}</p>}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={!out.trim() || go.isPending}>{go.isPending ? t("scene.writing") : t("scene.export")}</Button></div>
      </form>
    </Modal>
  );
}
