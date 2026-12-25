import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { api, type LeaderRow } from "../lib/api";
import { fmtParams } from "../lib/format";
import { Button, Empty, ErrorBox, Loading, Tag, compactCls } from "./ui";

/** cvlib's result next to the paper's: verified, off, only tried on a few images, or nothing yet. */
export function MeasuredTag({ row }: { row: LeaderRow }) {
  const { t } = useTranslation();
  if (row.measured != null) return <Tag tone={row.verified ? "accent" : "red"}>{t(row.verified ? "overview.ok" : "overview.off")} {row.measured.toFixed(1)}</Tag>;
  return <Tag>{t(row.trial ? "cmp.trial_ok" : "overview.pending")}</Tag>;
}

const cell = "border-b border-line px-2.5 py-2.5";

/** Published numbers of every model by task (first those of the task ``start``), and buttons that queue their evaluation or speed test. */
export function BenchmarkBoard({ start }: { start?: string }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  const [chosen, setTask] = useState<string | null>(null);
  const task = chosen ?? start ?? "detect";
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [mode, setMode] = useState<"trial" | "eval" | "bench">("trial");
  const [limit, setLimit] = useState("50");
  const run = useMutation({
    mutationFn: () => api.runLeaderboard({ recipes: [...picked], kind: mode === "bench" ? "bench" : "eval", limit: mode === "trial" ? Number(limit) : null }),
    onSuccess: (r) => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setPicked(new Set(r.errors.map((e) => e.recipe)));
    },
  });
  if (board.isLoading) return <Loading />;
  if (board.error) return <ErrorBox error={board.error} onRetry={() => board.refetch()} />;
  const all = board.data ?? [];
  if (all.length === 0) return <Empty>{t("cmp.no_board")}</Empty>;
  const tasks = [...new Set(all.map((r) => r.task))];
  const current = tasks.includes(task) ? task : tasks[0];
  const rows = all.filter((r) => r.task === current);
  const everyPicked = rows.every((r) => picked.has(r.recipe));
  const toggle = (names: string[], on: boolean) => setPicked((p) => {
    const next = new Set(p);
    names.forEach((n) => (on ? next.add(n) : next.delete(n)));
    return next;
  });
  const badLimit = mode === "trial" && !(Number.isInteger(Number(limit)) && Number(limit) >= 1);
  return (
    <div className="flex flex-col gap-3">
      <div role="tablist" aria-label={t("cmp.board")} className="flex flex-wrap gap-1">
        {tasks.map((k) => (
          <button key={k} type="button" role="tab" aria-selected={k === current} onClick={() => { setTask(k); setPicked(new Set()); run.reset(); }}
            className={`h-9 rounded-lg px-3 text-sm ${k === current ? "bg-accent-soft text-accent" : "text-muted hover:bg-hover"}`}>
            {t(`task.${k}`, { defaultValue: k })} <span className="num text-xs">{all.filter((r) => r.task === k).length}</span>
          </button>
        ))}
      </div>
      <p className="m-0 text-xs text-muted">{t("cmp.protocol", { metric: rows[0].metric_label, set: rows[0].set, n: rows[0].images })}</p>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <select aria-label={t("cmp.what")} className={compactCls} value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}>
          <option value="trial">{t("cmp.run_trial")}</option>
          <option value="eval">{t("cmp.run_eval")}</option>
          <option value="bench">{t("cmp.run_bench")}</option>
        </select>
        {mode === "trial" && <label className="flex items-center gap-2 text-muted"><input aria-label={t("cmp.trial_n")} type="number" min={1} className={`${compactCls} w-24`} value={limit} onChange={(e) => setLimit(e.target.value)} />{t("cmp.trial_n")}</label>}
        <Button variant="primary" disabled={picked.size === 0 || run.isPending || badLimit} onClick={() => run.mutate()}>{t("cmp.queue", { n: picked.size })}</Button>
      </div>
      {run.error && <ErrorBox error={run.error} />}
      {run.data && run.data.jobs.length > 0 && <p role="status" className="m-0 text-sm text-accent">{t("cmp.queued", { n: run.data.jobs.length })} <Link to="/experiments">{t("cmp.see_jobs")}</Link></p>}
      {run.data && run.data.errors.length > 0 && (
        <ul role="alert" className="m-0 list-none p-0 text-sm text-red">{run.data.errors.map((e) => <li key={e.recipe}>{e.recipe}: {e.error}</li>)}</ul>
      )}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[860px] border-separate border-spacing-0 text-sm">
          <thead>
            <tr className="text-left text-xs tracking-wider text-muted">
              <th scope="col" className="border-b border-line px-2.5 py-3"><input type="checkbox" aria-label={t("cmp.pick_all")} checked={everyPicked} onChange={(e) => toggle(rows.map((r) => r.recipe), e.target.checked)} /></th>
              {[t("overview.model_col"), t("cmp.published"), t("cmp.cvlib"), t("cmp.trial"), t("overview.params"), t("cmp.gflops"), t("cmp.latency"), t("cmp.input"), t("cmp.source")].map((h) => (
                <th key={h} scope="col" className="border-b border-line px-2.5 py-3 font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.recipe}>
                <td className={cell}><input type="checkbox" aria-label={t("cmp.pick", { name: r.name })} checked={picked.has(r.recipe)} onChange={(e) => toggle([r.recipe], e.target.checked)} /></td>
                <th scope="row" className={`${cell} text-left font-medium`}>
                  <div>{r.name}</div><div className="text-xs font-normal text-muted">{t(`family.${r.family}`)} · <Link to={`/experiments?new=${encodeURIComponent(r.recipe_id)}`}>{r.recipe}</Link></div>
                </th>
                <td className={`num ${cell}`}>{r.published.toFixed(1)}</td>
                <td className={cell}><MeasuredTag row={r} /></td>
                <td className={`num ${cell} text-muted`}>{r.trial ? <>{r.trial.value.toFixed(1)} ({t("cmp.images", { n: r.trial.images ?? "?" })}){r.trial.job != null && <> <Link to={`/experiments/${r.trial.job}`}>#{r.trial.job}</Link></>}</> : "—"}</td>
                <td className={`num ${cell}`}>{fmtParams(r.params)}</td>
                <td className={`num ${cell}`}>{r.gflops ?? "—"}</td>
                <td className={`num ${cell} text-muted`}>{r.speed?.latency_ms ? `${r.speed.latency_ms.toFixed(1)} ms` : "—"}</td>
                <td className={`num ${cell} text-muted`}>{r.input}</td>
                <td className={`${cell} max-w-[260px] text-xs text-muted`}>{r.source}{r.note && <div>{r.note}</div>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
