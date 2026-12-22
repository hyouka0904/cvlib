import { useInfiniteQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { NewJobDialog } from "../components/NewJobDialog";
import { Bar, Button, Card, Empty, ErrorBox, Loading, PageHeader, StatusBadge } from "../components/ui";
import { api, UNFINISHED, type Job } from "../lib/api";
import { fmtDuration, fmtTime } from "../lib/format";

export function JobActions({ job, compact = false }: { job: Job; compact?: boolean }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const act = useMutation({
    mutationFn: (a: "pause" | "resume" | "cancel") => api.action(job.id, a),
    onSuccess: (j) => {
      qc.setQueryData(["job", j.id], (old: Job | undefined) => (old ? { ...old, ...j } : old));
      void qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
  const cls = compact ? "h-9 px-3" : "";
  return (
    <div className="flex flex-wrap gap-2">
      {(job.status === "running" || job.status === "queued") && <Button className={cls} variant="ghost" disabled={act.isPending} onClick={() => act.mutate("pause")}>{t("exp.pause")}</Button>}
      {["paused", "failed", "cancelled"].includes(job.status) && <Button className={cls} disabled={act.isPending} onClick={() => act.mutate("resume")}>{t("exp.resume")}</Button>}
      {["running", "queued", "paused"].includes(job.status) && <Button className={cls} variant="danger" disabled={act.isPending} onClick={() => act.mutate("cancel")}>{t("exp.cancel")}</Button>}
      {act.error && <span role="alert" className="self-center text-xs text-red">{(act.error as Error).message}</span>}
    </div>
  );
}

export function Experiments() {
  const { t, i18n } = useTranslation();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [filter, setFilter] = useState<"active" | "all">("all");
  const [selected, setSelected] = useState<number[]>([]);
  const newRecipe = params.get("new");
  const [open, setOpen] = useState(!!newRecipe);
  useEffect(() => { if (newRecipe) setOpen(true); }, [newRecipe]);

  const q = useInfiniteQuery({
    queryKey: ["jobs", "list", filter],
    queryFn: ({ pageParam }) => api.jobs({ status: filter === "active" ? UNFINISHED : undefined, before: pageParam, limit: 50 }),
    initialPageParam: null as number | null,
    getNextPageParam: (last) => last.next,
  });
  const jobs = q.data?.pages.flatMap((p) => p.jobs) ?? [];
  const now = Date.now() / 1000;
  const toggle = (id: number) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));

  return (
    <>
      <PageHeader title={t("exp.title")}>
        {selected.length > 0 && <Button onClick={() => navigate(`/compare?jobs=${selected.join(",")}`)}>{t("exp.compare", { n: selected.length })}</Button>}
        <Button variant="primary" onClick={() => setOpen(true)}>{t("exp.new")}</Button>
      </PageHeader>
      <Card
        title={
          <div role="tablist" className="flex gap-1 rounded-[10px] bg-inner p-1 text-sm font-normal">
            {(["all", "active"] as const).map((f) => (
              <button key={f} role="tab" type="button" aria-selected={filter === f} onClick={() => setFilter(f)} className={clsx("h-8 rounded-lg px-3", filter === f ? "bg-panel text-text shadow" : "text-muted")}>{t(`exp.${f}`)}</button>
            ))}
          </div>
        }
      >
        {q.isLoading && <Loading />}
        {q.error && <ErrorBox error={q.error} onRetry={() => q.refetch()} />}
        {!q.isLoading && jobs.length === 0 && <Empty>{t("exp.empty")}</Empty>}
        {jobs.length > 0 && (
          <div className="relative overflow-x-auto">
            <table className="w-full min-w-[720px] border-separate border-spacing-0 text-sm">
              <thead>
                <tr className="text-left text-xs tracking-wider text-muted">
                  <th scope="col" className="w-10 border-b border-line px-2 py-2.5 font-medium"><span className="sr-only">{t("exp.select")}</span></th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium">#</th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium">{t("exp.name")}</th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium">{t("exp.kind")}</th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium">{t("exp.gpu")}</th>
                  <th scope="col" className="w-40 border-b border-line px-2 py-2.5 font-medium">{t("exp.status")}</th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium">{t("exp.created")}</th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium">{t("exp.duration")}</th>
                  <th scope="col" className="border-b border-line px-2 py-2.5 font-medium"><span className="sr-only">actions</span></th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((j) => {
                  const end = j.finished_at ?? (j.started_at ? now : null);
                  return (
                    <tr key={j.id} className="hover:bg-hover/40">
                      <td className="border-b border-line px-2 py-2"><input type="checkbox" aria-label={`${t("exp.select")} #${j.id}`} checked={selected.includes(j.id)} onChange={() => toggle(j.id)} className="h-4 w-4 accent-[var(--accent)]" /></td>
                      <td className="num border-b border-line px-2 py-2 text-muted">{j.id}</td>
                      <td className="max-w-72 border-b border-line px-2 py-2"><Link to={`/experiments/${j.id}`} className="block truncate">{j.name}</Link></td>
                      <td className="border-b border-line px-2 py-2 text-muted">{t(`kind.${j.kind}`)}</td>
                      <td className="num border-b border-line px-2 py-2 text-muted">{j.gpu_ids.length ? j.gpu_ids.join(",") : j.gpus || "CPU"}</td>
                      <td className="border-b border-line px-2 py-2">
                        <div className="flex flex-col items-start gap-1.5"><StatusBadge status={j.status} />{j.latest?.progress != null && <Bar value={j.latest.progress} height={4} />}</div>
                      </td>
                      <td className="border-b border-line px-2 py-2 whitespace-nowrap text-muted">{fmtTime(j.created_at, i18n.language)}</td>
                      <td className="border-b border-line px-2 py-2 whitespace-nowrap text-muted">{j.started_at && end ? fmtDuration(end - j.started_at, t) : "—"}</td>
                      <td className="border-b border-line px-2 py-2"><JobActions job={j} compact /></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {q.hasNextPage && <div className="mt-4 flex justify-center"><Button onClick={() => q.fetchNextPage()} disabled={q.isFetchingNextPage}>{t("exp.more")}</Button></div>}
      </Card>
      <NewJobDialog
        open={open}
        initialRecipe={newRecipe}
        onOpenChange={(o) => {
          setOpen(o);
          if (!o && newRecipe) setParams({}, { replace: true });
        }}
      />
    </>
  );
}
