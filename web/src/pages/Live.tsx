import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { Browse } from "../components/Browse";
import { RecipeOptions } from "../components/RecipeOptions";
import { Button, Card, Empty, ErrorBox, Field, PageHeader, Tag, inputCls, textareaCls } from "../components/ui";
import { api, type LiveStream } from "../lib/api";

const KINDS = ["camera", "url", "file"] as const;
const TONE = { starting: "blue", running: "accent", ended: "muted", failed: "red", stopped: "muted" } as const;
const active = (s?: LiveStream) => s?.state === "starting" || s?.state === "running";

export function Live() {
  const { t } = useTranslation();
  const client = useQueryClient();
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes });
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  const tasks = useQuery({ queryKey: ["tasks"], queryFn: api.tasks, staleTime: Infinity });
  const streams = useQuery({ queryKey: ["streams"], queryFn: api.streams, refetchInterval: (q) => (q.state.data?.some(active) ? 1000 : false) });
  const [kind, setKind] = useState<(typeof KINDS)[number]>("camera");
  const [source, setSource] = useState({ camera: "0", url: "", file: "" });
  const [loop, setLoop] = useState(false);
  const [recipe, setRecipe] = useState("builtin/recipes/dfine_s_coco.yaml");
  const [weights, setWeights] = useState("dfine_s");
  const [conf, setConf] = useState(0.3);
  const [overrides, setOverrides] = useState("");
  const [chosen, setChosen] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const refresh = () => client.invalidateQueries({ queryKey: ["streams"] });
  const upload = useMutation({ mutationFn: (f: File) => api.upload(f, f.name), onSuccess: (r) => setSource((s) => ({ ...s, file: r.path })) });
  const start = useMutation({
    mutationFn: () => api.startStream({ source: source[kind].trim(), recipe, weights: weights.trim() || undefined, conf, loop: kind === "file" && loop, overrides: overrides.split("\n").map((l) => l.trim()).filter(Boolean) }),
    onSuccess: (s) => { setChosen(s.id); refresh(); },
  });
  const stop = useMutation({ mutationFn: api.stopStream, onSettled: refresh });
  const remove = useMutation({ mutationFn: api.removeStream, onSettled: refresh });

  const list = streams.data ?? [];
  const shown = list.find((s) => s.id === chosen) ?? list.find(active) ?? list[0];
  const detail = useQuery({ queryKey: ["stream", shown?.id, shown?.state], queryFn: () => api.stream(shown!.id), enabled: !!shown, refetchInterval: active(shown) ? 1000 : false });

  // whole videos and pose tracks have no live picture
  const usable = (recipes.data ?? []).filter((r) => {
    const info = tasks.data?.find((x) => x.name === r.task);
    return r.task !== "action" && (!info || info.inputs === "image" || info.inputs === "pair");
  });
  const onRecipe = (id: string) => {
    setRecipe(id);
    setWeights(board.data?.find((r) => r.recipe_id === id)?.weights ?? "");
  };

  return (
    <>
      <PageHeader title={t("live.title")} subtitle={t("live.subtitle")} />
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[320px_1fr]">
        <div className="flex flex-col gap-5">
          <Card>
            <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); start.mutate(); }}>
              <div role="radiogroup" aria-label={t("live.source")} className="flex gap-1 rounded-[10px] bg-inner p-1">
                {KINDS.map((k) => (
                  <button key={k} type="button" role="radio" aria-checked={kind === k} onClick={() => setKind(k)}
                    className={clsx("h-9 flex-1 rounded-lg text-sm", kind === k ? "bg-panel text-text shadow" : "text-muted")}>{t(`live.kind_${k}`)}</button>
                ))}
              </div>
              {kind === "camera" && (
                <Field label={t("live.camera")} hint={t("live.camera_hint")} htmlFor="live-camera">
                  <input id="live-camera" type="number" min={0} step={1} required className={inputCls} value={source.camera} onChange={(e) => setSource({ ...source, camera: e.target.value })} />
                </Field>
              )}
              {kind === "url" && (
                <Field label={t("live.url")} hint={t("live.url_hint")} htmlFor="live-url">
                  <input id="live-url" required pattern="[A-Za-z]+://.+" className={`${inputCls} font-mono`} value={source.url} onChange={(e) => setSource({ ...source, url: e.target.value })} placeholder="rtsp://" />
                </Field>
              )}
              {kind === "file" && (
                <>
                  <Field label={t("live.path")} hint={t("live.path_hint")} htmlFor="live-file">
                    <div className="flex gap-2"><input id="live-file" required className={`${inputCls} font-mono`} value={source.file} onChange={(e) => setSource({ ...source, file: e.target.value })} /><Browse kind="video" value={source.file} onPick={(file) => setSource({ ...source, file })} /></div>
                  </Field>
                  <input ref={input} type="file" accept="video/*" hidden data-testid="live-upload" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) upload.mutate(f); }} />
                  <Button type="button" onClick={() => input.current?.click()} disabled={upload.isPending}>{upload.isPending ? t("live.uploading") : t("live.choose")}</Button>
                  {upload.error && <ErrorBox error={upload.error} />}
                  <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={loop} onChange={(e) => setLoop(e.target.checked)} />{t("live.loop")}</label>
                </>
              )}
              <Field label={t("inf.recipe")} htmlFor="live-recipe">
                <select id="live-recipe" className={inputCls} value={recipe} onChange={(e) => onRecipe(e.target.value)}>
                  <RecipeOptions recipes={usable} />
                </select>
              </Field>
              <Field label={t("inf.weights")} hint={t("inf.weights_hint")} htmlFor="live-weights">
                <div className="flex gap-2"><input id="live-weights" className={`${inputCls} font-mono`} value={weights} onChange={(e) => setWeights(e.target.value)} list="live-sources" /><Browse kind="weights" onPick={setWeights} /></div>
              </Field>
              <datalist id="live-sources">{(board.data ?? []).map((r) => <option key={r.weights} value={r.weights} />)}</datalist>
              <Field label={`${t("inf.conf")} ${conf.toFixed(2)}`} htmlFor="live-conf">
                <input id="live-conf" type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} className="accent-[var(--accent)]" />
              </Field>
              <details className="text-sm">
                <summary className="cursor-pointer text-muted">{t("exp.overrides")}</summary>
                <textarea aria-label={t("exp.overrides")} className={`${textareaCls} mt-2`} value={overrides} onChange={(e) => setOverrides(e.target.value)} />
              </details>
              <Button type="submit" variant="primary" disabled={start.isPending || upload.isPending}>{t("live.start")}</Button>
              {!weights.trim() && <p className="m-0 text-xs text-gold">{t("inf.random")}</p>}
              {start.error && <ErrorBox error={start.error} />}
            </form>
          </Card>
          {list.length > 0 && (
            <Card title={t("live.streams")}>
              <ul className="m-0 flex list-none flex-col gap-1 p-0" data-testid="live-list">
                {list.map((s) => (
                  <li key={s.id} className={clsx("flex items-center gap-2 rounded-lg px-2 py-1.5 text-sm", s.id === shown?.id && "bg-inner")}>
                    <button type="button" className="min-w-0 flex-1 truncate text-left" title={s.source} aria-pressed={s.id === shown?.id} onClick={() => setChosen(s.id)}>{s.source.split(/[\\/]/).pop() || s.source}</button>
                    <Tag tone={TONE[s.state]}>{t(`live.state.${s.state}`)}</Tag>
                    {!active(s) && <Button onClick={() => remove.mutate(s.id)} aria-label={`${t("live.remove")} ${s.source}`}>{t("live.remove")}</Button>}
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
        <div className="flex min-w-0 flex-col gap-5">
          {streams.error && <ErrorBox error={streams.error} onRetry={() => streams.refetch()} />}
          {stop.error && <ErrorBox error={stop.error} />}
          {shown ? <StreamView key={shown.id} s={shown} result={detail.data?.result} onStop={() => stop.mutate(shown.id)} stopping={stop.isPending} /> : <Card><Empty>{t("live.none")}</Empty></Card>}
        </div>
      </div>
    </>
  );
}

function StreamView({ s, result, onStop, stopping }: { s: LiveStream; result: unknown; onStop: () => void; stopping: boolean }) {
  const { t } = useTranslation();
  const facts: [string, string, string?][] = [
    [t("live.fps"), s.fps?.toFixed(1) ?? "–", s.source_fps ? t("live.of_source", { fps: s.source_fps.toFixed(1) }) : undefined],
    [t("live.latency"), s.latency_ms ? `${s.latency_ms.mean.toFixed(0)} ms` : "–", s.latency_ms ? t("live.p95", { ms: s.latency_ms.p95.toFixed(0) }) : undefined],
    [t("live.model"), s.model_ms != null ? `${s.model_ms.toFixed(0)} ms` : "–"],
    [t("live.skipped"), `${s.skipped} / ${s.skipped + s.frames}`],
  ];
  return (
    <>
      <Card title={s.recipe.split("/").pop()} extra={active(s) ? <Button onClick={onStop} disabled={stopping}>{t("live.stop")}</Button> : undefined}>
        {s.error && <ErrorBox error={new Error(s.error)} />}
        {s.state === "starting" ? <Empty>{t("live.starting")}</Empty> : s.frames > 0 && (
          <img src={`/api/streams/${s.id}/${active(s) ? "video" : "picture"}`} alt={t("live.picture")} data-testid="live-picture" className="block h-auto w-full rounded-lg" />
        )}
        <dl className="mt-4 mb-0 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {facts.map(([k, v, note]) => (
            <div key={k}><dt className="text-xs text-muted">{k}</dt><dd className="num m-0 text-lg font-bold">{v}</dd>{note && <div className="num text-xs text-muted">{note}</div>}</div>
          ))}
        </dl>
      </Card>
      {result != null && <Card title={t("live.result")}><pre className="m-0 max-h-80 overflow-auto rounded-[10px] bg-inner p-3 font-mono text-xs">{JSON.stringify(result, null, 2).slice(0, 20000)}</pre></Card>}
    </>
  );
}
