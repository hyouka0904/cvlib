import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { DetectionView } from "../components/DetectionView";
import { IconUpload } from "../components/icons";
import { Button, Card, Empty, ErrorBox, Field, PageHeader, inputCls } from "../components/ui";
import { api } from "../lib/api";

export function Inference() {
  const { t } = useTranslation();
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes });
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  const [recipe, setRecipe] = useState("builtin/recipes/dfine_s_coco.yaml");
  const [weights, setWeights] = useState("dfine_s");
  const [conf, setConf] = useState(0.3);
  const [file, setFile] = useState<File | null>(null);
  const [hl, setHl] = useState<number | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  const run = useMutation({ mutationFn: (f: File) => api.predict(f, recipe, weights, conf) });

  // picking a recipe suggests its official weights
  const onRecipe = (id: string) => {
    setRecipe(id);
    const row = board.data?.find((r) => r.recipe_id === id);
    setWeights(row?.weights ?? "");
  };
  const pick = (f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setHl(null);
    run.mutate(f);
  };
  const dets = run.data?.detections ?? [];

  return (
    <>
      <PageHeader title={t("inf.title")} />
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[320px_1fr]">
        <Card className="flex flex-col gap-4">
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (file) run.mutate(file); }}>
            <Field label={t("inf.recipe")} htmlFor="inf-recipe">
              <select id="inf-recipe" className={inputCls} value={recipe} onChange={(e) => onRecipe(e.target.value)}>
                {(recipes.data ?? []).map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
              </select>
            </Field>
            <Field label={t("inf.weights")} hint={t("inf.weights_hint")} htmlFor="inf-weights">
              <input id="inf-weights" className={`${inputCls} font-mono`} value={weights} onChange={(e) => setWeights(e.target.value)} list="inf-sources" />
            </Field>
            <datalist id="inf-sources">{(board.data ?? []).map((r) => <option key={r.weights} value={r.weights} />)}</datalist>
            <Field label={`${t("inf.conf")} ${conf.toFixed(2)}`} htmlFor="inf-conf">
              <input id="inf-conf" type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} className="accent-[var(--accent)]" />
            </Field>
            <input ref={input} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files?.[0])} />
            <div className="flex gap-2">
              <Button variant="primary" className="flex-1" onClick={() => input.current?.click()} disabled={run.isPending}>{t("overview.open_image")}</Button>
              <Button type="submit" disabled={!file || run.isPending}>{run.isPending ? t("inf.running") : t("inf.run")}</Button>
            </div>
          </form>
          {!weights && <p className="m-0 text-xs text-gold">{t("inf.random")}</p>}
          {run.data && (
            <div className="text-xs text-muted">
              <div>{t("inf.detections", { n: dets.length })} · {t("inf.time", { ms: run.data.time_ms, device: run.data.device })}</div>
              <div className="mt-1 break-all">{run.data.weights}</div>
            </div>
          )}
        </Card>
        <div className="flex min-w-0 flex-col gap-5">
          {run.error && <ErrorBox error={run.error} />}
          <Card>
            {url && run.data ? (
              <DetectionView src={url} width={run.data.width} height={run.data.height} detections={dets} highlight={hl} />
            ) : (
              <button
                type="button"
                onClick={() => input.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files[0]); }}
                className="flex min-h-72 w-full flex-col items-center justify-center gap-3 rounded-xl border-[1.5px] border-dashed border-dash text-muted hover:border-accent-line"
              >
                <IconUpload size={32} className="text-accent" />
                {run.isPending ? t("inf.running") : t("inf.drop")}
              </button>
            )}
          </Card>
          {run.data && (
            <Card title={t("inf.detections", { n: dets.length })}>
              {dets.length === 0 ? <Empty>{t("common.none")}</Empty> : (
                <div className="max-h-80 overflow-auto">
                  <table className="w-full border-separate border-spacing-0 text-sm">
                    <thead><tr className="text-left text-xs text-muted"><th className="border-b border-line px-2 py-2 font-medium">{t("inf.label")}</th><th className="border-b border-line px-2 py-2 font-medium">{t("inf.score")}</th><th className="border-b border-line px-2 py-2 font-medium">{t("inf.box")}</th></tr></thead>
                    <tbody>
                      {dets.map((d, i) => (
                        <tr key={i} onMouseEnter={() => setHl(i)} onMouseLeave={() => setHl(null)} onFocus={() => setHl(i)} tabIndex={0} className="hover:bg-hover/50">
                          <td className="border-b border-line px-2 py-1.5">{d.name}</td>
                          <td className="num border-b border-line px-2 py-1.5">{d.score.toFixed(3)}</td>
                          <td className="num border-b border-line px-2 py-1.5 text-muted">{d.box.map((v) => v.toFixed(0)).join(", ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          )}
        </div>
      </div>
    </>
  );
}
