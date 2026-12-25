import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate, useSearchParams } from "react-router-dom";
import clsx from "clsx";

import { Browse } from "../components/Browse";
import { DetectionView } from "../components/DetectionView";
import { HeatCard } from "../components/HeatCard";
import { KeypointOverlay } from "../components/KeypointOverlay";
import { RecipeOptions } from "../components/RecipeOptions";
import { TableCard } from "../components/TaskReport";
import { IconUpload } from "../components/icons";
import { Button, Card, Empty, ErrorBox, Field, PageHeader, inputCls, textareaCls } from "../components/ui";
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
  const [segAlpha, setSegAlpha] = useState(0.5);
  const input = useRef<HTMLInputElement>(null);
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  const [boxes, setBoxes] = useState("");
  const task = recipes.data?.find((r) => r.id === recipe)?.task;
  const isKpt = task === "keypoint";
  const tasks = useQuery({ queryKey: ["tasks"], queryFn: api.tasks, staleTime: Infinity });
  const reads = tasks.data?.find((x) => x.name === task)?.inputs ?? "image";
  const [overrides, setOverrides] = useState("");
  const [second, setSecond] = useState<File | null>(null); // optical flow: the later image; video objects: the first frame's mask
  const run = useMutation({ mutationFn: (f: File) => api.predict(f, recipe, weights, conf, isKpt && boxes.trim() ? boxes.trim() : undefined, reads === "pair" && second ? second : undefined, overrides.trim() || undefined) });
  const navigate = useNavigate();
  const [mode, setMode] = useState<"image" | "video">("image");
  const videoInput = useRef<HTMLInputElement>(null);
  const video = useMutation({
    mutationFn: async (f: File) => {
      const up = await api.upload(f, f.name);
      const mask = reads === "video_mask" && second ? await api.upload(second, second.name) : null;
      const args = [up.path, "--conf", String(conf), ...(weights ? ["--weights", weights] : []), ...(mask ? ["--mask", mask.path] : [])];
      return api.addJob({ recipe, kind: "predict", name: `predict ${up.name}`, overrides: overrides.split("\n").map((l) => l.trim()).filter(Boolean), extra_args: args });
    },
    onSuccess: (job) => navigate(`/experiments/${job.id}`),
  });

  // a model trained here brings its recipe, its settings and its checkpoint
  const [params, setParams] = useSearchParams();
  const jobId = Number(params.get("job")) || null;
  const trained = useQuery({ queryKey: ["jobs", "trained"], queryFn: () => api.jobs({ status: ["done"], limit: 100 }) });
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null });
  const mine = (trained.data?.jobs ?? []).filter((j) => j.kind === "train" && j.recipe_id);
  const used = useRef<number | null>(null);
  useEffect(() => {
    const j = job.data;
    if (!j?.recipe_id || !j.checkpoint || used.current === j.id) return;
    used.current = j.id;
    setRecipe(j.recipe_id);
    setWeights(j.checkpoint);
    setOverrides(j.overrides.join("\n"));
    setSecond(null);
  }, [job.data]);

  // picking a recipe suggests its official weights
  const onRecipe = (id: string) => {
    if (id.startsWith("job:")) { setParams({ job: id.slice(4) }, { replace: true }); return; }
    if (jobId) { setParams({}, { replace: true }); used.current = null; setOverrides(""); }
    setRecipe(id);
    const row = board.data?.find((r) => r.recipe_id === id);
    setWeights(row?.weights ?? "");
    setSecond(null);
    const kind = tasks.data?.find((x) => x.name === recipes.data?.find((r) => r.id === id)?.task)?.inputs;
    if (kind === "video" || kind === "video_mask") setMode("video");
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
          <div role="radiogroup" aria-label={t("inf.mode")} className="flex gap-1 rounded-[10px] bg-inner p-1">
            {(["image", "video"] as const).map((m) => (
              <button key={m} type="button" role="radio" aria-checked={mode === m} onClick={() => setMode(m)}
                className={clsx("h-9 flex-1 rounded-lg text-sm", mode === m ? "bg-panel text-text shadow" : "text-muted")}>{t(`inf.${m}`)}</button>
            ))}
          </div>
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (file) run.mutate(file); }}>
            <Field label={t("inf.recipe")} htmlFor="inf-recipe">
              <select id="inf-recipe" className={inputCls} value={jobId && job.data?.checkpoint ? `job:${jobId}` : recipe} onChange={(e) => onRecipe(e.target.value)}>
                {(mine.length > 0 || jobId) && (
                  <optgroup label={t("data.src_job")}>
                    {[...mine, ...(job.data?.checkpoint && !mine.some((j) => j.id === jobId) ? [job.data] : [])].map((j) => <option key={j.id} value={`job:${j.id}`}>#{j.id} {j.name}</option>)}
                  </optgroup>)}
                <RecipeOptions recipes={recipes.data ?? []} />
              </select>
            </Field>
            <Field label={t("inf.weights")} hint={t("inf.weights_hint")} htmlFor="inf-weights">
              <div className="flex gap-2"><input id="inf-weights" className={`${inputCls} font-mono`} value={weights} onChange={(e) => setWeights(e.target.value)} list="inf-sources" /><Browse kind="weights" onPick={setWeights} /></div>
            </Field>
            <datalist id="inf-sources">{(board.data ?? []).map((r) => <option key={r.weights} value={r.weights} />)}</datalist>
            <Field label={`${t("inf.conf")} ${conf.toFixed(2)}`} htmlFor="inf-conf">
              <input id="inf-conf" type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} className="accent-[var(--accent)]" />
            </Field>
            <details className="text-sm">
              <summary className="cursor-pointer text-muted">{t("exp.overrides")}</summary>
              <textarea aria-label={t("exp.overrides")} className={`${textareaCls} mt-2`} value={overrides} onChange={(e) => setOverrides(e.target.value)} placeholder="data.gallery.root=/data/products" />
              <p className="mt-1 mb-0 text-xs text-muted">{t("inf.overrides_hint")}</p>
            </details>
            {isKpt && (
              <Field label={t("inf.kpt_boxes")} hint={t("inf.kpt_boxes_hint")} htmlFor="inf-boxes">
                <input id="inf-boxes" className={`${inputCls} font-mono`} value={boxes} onChange={(e) => setBoxes(e.target.value)} placeholder="[[10, 20, 80, 120]]" />
              </Field>
            )}
            {((mode === "image" && reads === "pair") || (mode === "video" && reads === "video_mask")) && (
              <Field label={t(reads === "pair" ? "inf.second" : "inf.first_mask")} hint={t(reads === "pair" ? "inf.second_hint" : "inf.first_mask_hint")} htmlFor="inf-second">
                <input id="inf-second" type="file" accept="image/*" className={inputCls} onChange={(e) => setSecond(e.target.files?.[0] ?? null)} />
              </Field>
            )}
            {mode === "image" && (reads === "video" || reads === "video_mask") && <p className="m-0 text-xs text-gold">{t("inf.needs_video")}</p>}
            <input ref={input} type="file" accept="image/*" hidden onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
            <input ref={videoInput} type="file" accept="video/*" hidden onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) video.mutate(f); }} />
            {mode === "video" ? (
              <>
                <Button variant="primary" onClick={() => videoInput.current?.click()} disabled={video.isPending}>{video.isPending ? t("inf.uploading") : t("inf.open_video")}</Button>
                <p className="m-0 text-xs text-muted">{t("inf.video_hint")}</p>
                {video.error && <ErrorBox error={video.error} />}
              </>
            ) : (
            <div className="flex gap-2">
              <Button variant="primary" className="flex-1" onClick={() => input.current?.click()} disabled={run.isPending}>{t("overview.open_image")}</Button>
              <Button type="submit" disabled={!file || run.isPending}>{run.isPending ? t("inf.running") : t("inf.run")}</Button>
            </div>
            )}
          </form>
          {!weights && <p className="m-0 text-xs text-gold">{t("inf.random")}</p>}
          {run.data && (
            <div className="text-xs text-muted">
              <div>{run.data.output ? t("report.output") : run.data.classification ? t("inf.classification") : run.data.segmentation ? t("inf.seg_done") : run.data.keypoints ? t("inf.kpt_done", { n: run.data.keypoints.length }) : t("inf.detections", { n: dets.length })} · {t("inf.time", { ms: run.data.time_ms, device: run.data.device })}</div>
              {run.data.task === "instance_seg" && <div className="mt-1">{t("inf.masks")}</div>}
              <div className="mt-1 break-all">{run.data.weights}</div>
            </div>
          )}
        </Card>
        <div className="flex min-w-0 flex-col gap-5">
          {run.error && <ErrorBox error={run.error} />}
          <Card>
            {mode === "image" && url && run.data?.output ? (
              <img src={run.data.output.image_jpg ? `data:image/jpeg;base64,${run.data.output.image_jpg}` : url} alt={t("report.output")} data-testid="inf-output" className="block h-auto w-full" />
            ) : mode === "image" && url && run.data?.segmentation ? (
              <div className="relative" data-testid="inf-seg">
                <img src={url} alt="" className="block h-auto w-full" />
                <img src={`data:image/png;base64,${run.data.segmentation.color_png}`} alt={t("inf.seg_mask")} className="absolute inset-0 h-full w-full [image-rendering:pixelated]" style={{ opacity: segAlpha }} />
              </div>
            ) : mode === "image" && url && run.data?.keypoints ? (
              <KeypointOverlay src={url} width={run.data.width} height={run.data.height} instances={run.data.keypoints} edges={run.data.skeleton?.edges ?? []} minScore={conf} highlight={hl} />
            ) : mode === "image" && url && run.data ? (
              <DetectionView src={url} width={run.data.width} height={run.data.height} detections={dets} highlight={hl} />
            ) : (
              <button
                type="button"
                onClick={() => (mode === "video" ? videoInput : input).current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (mode === "video") { if (f) video.mutate(f); } else pick(f); }}
                className="flex min-h-72 w-full flex-col items-center justify-center gap-3 rounded-xl border-[1.5px] border-dashed border-dash text-muted hover:border-accent-line"
              >
                <IconUpload size={32} className="text-accent" />
                {mode === "video" ? (video.isPending ? t("inf.uploading") : t("inf.drop_video")) : run.isPending ? t("inf.running") : t("inf.drop")}
              </button>
            )}
          </Card>
          {run.data?.output && (
            <>
              {run.data.output.tables.map((x) => <TableCard key={x.title} table={x} />)}
              <Card title={t("report.json")}><pre className="m-0 max-h-80 overflow-auto rounded-[10px] bg-inner p-3 font-mono text-xs">{JSON.stringify(run.data.output.data, null, 2)}</pre></Card>
            </>
          )}
          {run.data?.classification && (
            <Card title={t("inf.classification")}>
              <div className="mb-2 text-lg font-bold" data-testid="inf-class">{run.data.classification.name} <span className="num text-sm font-normal text-muted">{(run.data.classification.score * 100).toFixed(1)}%</span></div>
              <ol className="m-0 pl-5 text-sm">{run.data.classification.top.map((c) => <li key={c.label}>{c.name} <span className="num text-muted">{(c.score * 100).toFixed(1)}%</span></li>)}</ol>
            </Card>
          )}
          {run.data?.segmentation && (
            <Card title={t("inf.segmentation")} extra={
              <label className="flex items-center gap-2 text-xs text-muted">{t("mask.opacity")}
                <input type="range" min={0} max={1} step={0.05} value={segAlpha} onChange={(e) => setSegAlpha(Number(e.target.value))} aria-label={t("mask.opacity")} />
              </label>
            }>
              <ul className="m-0 flex list-none flex-col gap-1.5 p-0 text-sm" data-testid="inf-seg-classes">
                {run.data.segmentation.classes.map((c) => (
                  <li key={c.id} className="flex items-center gap-2">
                    <span className="h-3 w-3 rounded-sm" style={{ background: c.color }} />{c.name}
                    <span className="num ml-auto text-muted">{(c.share * 100).toFixed(1)}%</span>
                  </li>
                ))}
              </ul>
            </Card>
          )}
          {run.data?.keypoints && (
            <Card title={t("inf.keypoints")} extra={run.data.whole_image_box ? <span className="text-xs text-gold">{t("inf.kpt_whole_image")}</span> : undefined}>
              <p className="mt-0 mb-2 text-xs text-muted">{t("inf.kpt_coords")}</p>
              {run.data.keypoints.map((it) => (
                <details key={it.index} className="mb-1" onMouseEnter={() => setHl(it.index)} onMouseLeave={() => setHl(null)} data-testid="inf-kpt-instance">
                  <summary className="cursor-pointer text-sm">#{it.index + 1} · {t("inf.box")} {it.box.map((v) => v.toFixed(0)).join(", ")} · {t("inf.score")} {it.score.toFixed(2)}</summary>
                  <table className="w-full text-xs">
                    <tbody>{it.keypoints.map((p) => <tr key={p.name} className={p.score < conf ? "text-muted" : ""}><td>{p.name}</td><td className="num text-right">{p.x.toFixed(1)}, {p.y.toFixed(1)}</td><td className="num text-right">{p.score.toFixed(2)}</td></tr>)}</tbody>
                  </table>
                </details>
              ))}
            </Card>
          )}
          {run.data && !run.data.output && !run.data.classification && !run.data.segmentation && !run.data.keypoints && (
            <Card title={t("inf.detections", { n: dets.length })}>
              {dets.length === 0 ? <Empty>{t("inf.none_found")}</Empty> : (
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
          {mode === "image" && file && run.data && <HeatCard ask={{ file, second: reads === "pair" && second ? second : undefined, recipe, weights, overrides: overrides.trim() || undefined }} />}
        </div>
      </div>
    </>
  );
}
