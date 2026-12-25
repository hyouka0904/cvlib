import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { api, UNFINISHED, type CompareRow, type LeaderRow } from "../lib/api";
import { Button, Card, ErrorBox, Loading, Tag, compactCls } from "./ui";

const cell = "border-b border-line px-2.5 py-2.5";
const ERRORS = ["cls", "loc", "both", "dupe", "bkg", "miss"] as const;
const TONE = { bad: "red", note: "gold", ok: "accent" } as const;
const linkCls = "inline-flex h-9 items-center rounded-lg border border-line2 px-3 text-sm no-underline";

const nameOf = (r: CompareRow) => (r.id != null ? `#${r.id} ${r.label}` : r.label);

function Head({ names }: { names: string[] }) {
  return <thead><tr className="text-left text-xs text-muted">{names.map((n) => <th key={n} scope="col" className="border-b border-line px-2.5 py-2 font-medium">{n}</th>)}</tr></thead>;
}

/** The settings of a training that say which data it uses and for how long. */
export const sameData = (overrides: string[]) => overrides.filter((o) => /^(data\.(train|val)\.|num_classes=|num_keypoints=|schedule\.epochs=)/.test(o));

/** A paper's score on COCO says nothing about your data. What does: its model, trained on the same data as yours. */
function TrainPapers({ rows, board, jobs, papers }: { rows: CompareRow[]; board: LeaderRow[]; jobs: number[]; papers: string[] }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const ref = rows.find((r) => r.id != null && r.kind === "train" && r.status === "done");
  const job = useQuery({ queryKey: ["job", ref?.id], queryFn: () => api.job(ref!.id!), enabled: ref != null });
  const add = useMutation({
    mutationFn: (m: LeaderRow) => api.addJob({ recipe: m.recipe_id, kind: "train", name: `${m.name} (${t("cmp.same_data", { id: ref!.id })})`,
      gpus: job.data!.gpus, overrides: sameData(job.data!.overrides), extra_args: ["--weights", m.weights] }),
    onSuccess: (j) => navigate(`/compare?jobs=${[...jobs, j.id].join(",")}&papers=${papers.join(",")}`),
  });
  const data = sameData(job.data?.overrides ?? []);
  if (!["data.train.ann_file=", "data.val.ann_file="].every((k) => data.some((o) => o.startsWith(k)))) return null; // its data is the recipe's own
  const models = rows.filter((r) => r.kind === "paper" && r.task === ref!.task && r.group !== ref!.group).flatMap((r) => board.filter((b) => b.recipe === r.recipe && b.weights))
    .filter((m) => !rows.some((r) => r.id != null && r.group === ref!.group && r.recipe === m.recipe)); // done already
  if (!models.length) return null;
  return (
    <div className="rounded-lg border border-accent/40 px-3 py-2.5 text-sm">
      <p className="m-0">{t("cmp.train_same", { id: ref!.id })}</p>
      <div className="mt-2 flex flex-wrap gap-2">
        {models.map((m) => <Button key={m.recipe} disabled={add.isPending} onClick={() => add.mutate(m)}>{t("cmp.train_model", { name: m.name })}</Button>)}
      </div>
      {add.error && <ErrorBox error={add.error} />}
    </div>
  );
}

/** Experiments and published models side by side, and what makes them hard to compare. All text and numbers come from
 * the server, so the terminal, this page and the exported files say the same. */
export function CompareReport({ jobs, papers, onPapers }: { jobs: number[]; papers: string[]; onPapers: (p: string[]) => void }) {
  const { t, i18n } = useTranslation();
  const lang = i18n.language.startsWith("zh") ? "zh-TW" : "en";
  const board = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard });
  const rep = useQuery({
    queryKey: ["compare", jobs, papers, lang], queryFn: () => api.compare(jobs, papers, lang), placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.rows.some((r) => UNFINISHED.includes(r.status)) ? 15000 : false),
  });
  const free = (board.data ?? []).filter((r) => !papers.includes(r.recipe));
  const tasks = [...new Set(free.map((r) => r.task))];
  const rows = rep.data?.rows ?? [];
  const checks = rep.data?.checks ?? [];
  const broken = rows.filter((r) => r.errors);
  return (
    <Card title={t("cmp.report")} extra={
      <span className="flex flex-wrap items-center gap-2">
        <select aria-label={t("cmp.add_paper")} className={compactCls} value="" onChange={(e) => e.target.value && onPapers([...papers, e.target.value])}>
          <option value="">{t("cmp.add_paper")}</option>
          {tasks.map((k) => (
            <optgroup key={k} label={t(`task.${k}`, { defaultValue: k })}>
              {free.filter((r) => r.task === k).map((r) => <option key={r.recipe} value={r.recipe}>{r.name} · {r.metric_label} {r.published}</option>)}
            </optgroup>
          ))}
        </select>
        {rows.length > 0 && (["md", "csv"] as const).map((f) => <a key={f} href={api.compareExportUrl(jobs, papers, lang, f)} download className={linkCls}>{t(`cmp.export_${f}`)}</a>)}
      </span>}>
      {rep.error ? <ErrorBox error={rep.error} onRetry={() => rep.refetch()} /> : rep.isLoading ? <Loading /> : (
        <div className="flex flex-col gap-5">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <Head names={[t("overview.model"), t("cmp.metric"), t("cmp.score"), t("cmp.group"), t("cmp.published"), t("cmp.epoch"), t("cmp.params"), t("cmp.gflops"), t("cmp.latency")]} />
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id ?? r.label}>
                    <th scope="row" className={`${cell} text-left font-medium`}>
                      <span className="flex flex-wrap items-center gap-2">
                        {r.id != null ? <Link to={`/experiments/${r.id}`}>{nameOf(r)}</Link> : r.label}
                        {r.external && <Tag tone="blue">{t("ext.tag")}</Tag>}
                        {r.kind === "paper" && <Tag>{t("cmp.published")}</Tag>}
                        {r.kind === "paper" && (
                          <button type="button" aria-label={t("cmp.remove", { name: r.label })} className="h-7 rounded-md px-2 text-muted hover:bg-hover" onClick={() => onPapers(papers.filter((p) => p !== r.recipe))}>✕</button>)}
                      </span>
                    </th>
                    <td className={`${cell} text-muted`}>{r.metric ?? "—"}</td>
                    <td className={`${cell} num ${r.best ? "font-bold text-accent" : ""}`}>{r.best && "★ "}{r.score || "—"} {r.trial && <Tag tone="gold">{t("cmp.trial_ok")}</Tag>}{r.seen && <Tag tone="red">{t("cmp.seen")}</Tag>}</td>
                    <td className={`${cell} num`}>{r.group ?? "—"}</td>
                    <td className={`${cell} num`}>{r.paper_score || "—"}</td>
                    <td className={`${cell} num`}>{r.epoch ?? "—"}</td>
                    <td className={`${cell} num`}>{r.size_text || "—"}</td>
                    <td className={`${cell} num`}>{r.gflops ?? "—"}</td>
                    <td className={`${cell} num`}>{r.speed_text ? `${r.speed_text} ms` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mb-0 mt-2 text-xs text-muted">{t("cmp.group_hint")}</p>
          </div>
          {checks.length > 0 && (
            <section aria-label={t("cmp.fair")}>
              <h3 className="mb-2 mt-0 text-sm">{t("cmp.fair")}</h3>
              <ul className="m-0 flex list-none flex-col gap-2 p-0 text-sm">
                {checks.map((c) => (
                  <li key={c.key} className="rounded-lg border border-line px-3 py-2">
                    <span className="flex flex-wrap items-center gap-2"><Tag tone={TONE[c.level]}>{t(`cmp.level_${c.level}`)}</Tag><b>{c.title}</b>{c.level !== "ok" && <span>{c.text}</span>}</span>
                    {c.level !== "ok" && (
                      <ul className="mb-0 mt-1.5 list-none p-0 text-xs text-muted">
                        {c.groups.map((g, i) => <li key={i} className="break-words py-0.5"><span className="text-text">{g.models}</span> · {g.value}</li>)}
                      </ul>)}
                  </li>
                ))}
              </ul>
            </section>)}
          <TrainPapers rows={rows} board={board.data ?? []} jobs={jobs} papers={papers} />
          <details>
            <summary className="cursor-pointer text-sm">{t("cmp.conditions")}</summary>
            <div className="overflow-x-auto">
              <table className="mt-2 w-full border-collapse text-xs">
                <Head names={[t("overview.model"), t("cmp.data"), t("cmp.input"), t("cmp.training"), t("cmp.hardware"), t("cmp.source")]} />
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.id ?? r.label} className="align-top">
                      <th scope="row" className={`${cell} text-left font-medium`}>{nameOf(r)}</th>
                      <td className={cell}>{r.data || "—"}{r.images != null && ` (${t("cmp.n_images", { n: r.images })})`}</td>
                      <td className={`${cell} num`}>{r.input ?? "—"}</td>
                      <td className={cell}>{r.training ?? "—"}</td>
                      <td className={cell}>{r.hardware ?? "—"}</td>
                      <td className={cell}>{r.source}{r.note && <span className="block text-muted">{r.note}</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
          {broken.length > 0 && (
            <section aria-label={t("exp.errors")} className="overflow-x-auto">
              <h3 className="mb-1 mt-0 text-sm">{t("exp.errors")}</h3>
              <table className="w-full border-collapse text-sm">
                <Head names={[t("overview.model"), ...ERRORS.map((k) => t(`exp.err_${k}`))]} />
                <tbody>
                  {broken.map((r) => (
                    <tr key={r.id ?? r.label}>
                      <th scope="row" className={`${cell} text-left font-medium`}>{nameOf(r)}</th>
                      {ERRORS.map((k) => <td key={k} className={`${cell} num`}>+{((r.errors?.[k] ?? 0) * 100).toFixed(1)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>)}
        </div>)}
    </Card>
  );
}
