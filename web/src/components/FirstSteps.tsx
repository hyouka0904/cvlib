import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";
import { create } from "zustand";

import { ann } from "../lib/annotate";
import { api } from "../lib/api";
import { Button, Card, ErrorBox } from "./ui";

const HIDDEN = "cvlib.steps.hidden", COMPARED = "cvlib.steps.compared";

function read(key: string): boolean {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}
function write(key: string, on: boolean) {
  try {
    if (on) localStorage.setItem(key, "1");
    else localStorage.removeItem(key);
  } catch {
    // private mode: forgotten next time
  }
}

export const useSteps = create<{ hidden: boolean; hide: () => void; show: () => void }>((set) => ({
  hidden: read(HIDDEN),
  hide: () => { write(HIDDEN, true); set({ hidden: true }); },
  show: () => { write(HIDDEN, false); set({ hidden: false }); },
}));

/** The comparison page was opened with an experiment. */
export const markCompared = () => write(COMPARED, true);

/** The way from data to a comparison. What is done is read from the projects and the queue, so a step may be done
 * anywhere, in the terminal too. */
export function FirstSteps() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { hidden, hide } = useSteps();
  const projects = useQuery({ queryKey: ["ann", "projects"], queryFn: ann.projects, enabled: !hidden });
  const jobs = useQuery({ queryKey: ["jobs", "steps"], queryFn: () => api.jobs({ limit: 200 }), enabled: !hidden, refetchInterval: 15000 });
  const practice = useMutation({
    mutationFn: ann.practice,
    onSuccess: (d) => { void qc.invalidateQueries({ queryKey: ["ann"] }); navigate(`/data/${d.id}`); },
  });
  if (hidden || !projects.data || !jobs.data?.jobs) return null;
  const project = projects.data.filter((p) => (p.items ?? 0) > 0).sort((a, b) => b.id - a.id)[0];
  const trained = jobs.data.jobs.filter((j) => j.kind === "train");
  const finished = trained.find((j) => j.status === "done");
  const steps = [
    { id: "data", done: !!project, actions: <>
      <Button variant={project ? "outline" : "primary"} disabled={practice.isPending} onClick={() => practice.mutate()}>{t("steps.practice")}</Button>
      <Link to="/data">{t("steps.own")}</Link></> },
    { id: "train", done: trained.length > 0, actions: <>
      <Link to={project?.datasets?.[0] ? `/data/${project.datasets[0].id}` : "/data"}>{t("steps.open_data")}</Link>
      <Link to="/models">{t("steps.own_model")}</Link></> },
    { id: "watch", done: !!finished, actions: <Link to={trained[0] ? `/experiments/${trained[0].id}` : "/experiments"}>{t("steps.open_job")}</Link> },
    { id: "compare", done: !!finished && read(COMPARED), actions: <Link to={`/compare?jobs=${finished?.id ?? ""}`}>{t("steps.open_compare")}</Link> },
  ];
  const now = steps.findIndex((s) => !s.done);
  return (
    <Card title={t("steps.title")} extra={<button type="button" className="text-sm text-muted hover:underline" onClick={hide}>{t("steps.hide")}</button>}>
      <p className="mb-3 mt-0 text-sm text-muted">{t(now < 0 ? "steps.all_done" : "steps.intro")}</p>
      <ol className="m-0 grid list-none gap-3 p-0 sm:grid-cols-2 xl:grid-cols-4">
        {steps.map((s, i) => (
          <li key={s.id} aria-current={i === now ? "step" : undefined} className={`flex flex-col gap-2 rounded-xl border p-3.5 ${i === now ? "border-accent" : "border-line"}`}>
            <span className="flex items-center gap-2 text-sm font-semibold">
              <span className={`num flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs ${s.done ? "bg-accent text-accent-ink" : "bg-inner text-muted"}`}>
                {s.done ? <span role="img" aria-label={t("steps.done")}>✓</span> : i + 1}
              </span>
              {t(`steps.${s.id}`)}
            </span>
            <span className="flex-1 text-[13px] text-muted">{t(`steps.${s.id}_hint`)}</span>
            {(i === now || s.done) && <span className="flex flex-wrap items-center gap-3 text-sm">{s.actions}</span>}
          </li>
        ))}
      </ol>
      {practice.error && <div className="mt-3"><ErrorBox error={practice.error} /></div>}
    </Card>
  );
}
