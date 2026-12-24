// LoRA and distillation: what they add to a recipe.
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";

import { api } from "../lib/api";
import { compactCls } from "./ui";

export interface Tuning { rank: string; teacher: string; weight: string }
export const NO_TUNING: Tuning = { rank: "", teacher: "", weight: "1" };

/** The overrides for the choices; `folder` gives where a finished training keeps its files. */
export function writeTuning(x: Tuning, folder: (id: number) => string | undefined): string[] {
  const out: string[] = [];
  if (Number(x.rank) > 0) out.push(`lora={rank: ${Number(x.rank)}}`);
  const dir = x.teacher ? folder(Number(x.teacher)) : undefined;
  if (dir) out.push(`distill={teacher: {recipe: ${JSON.stringify(`${dir}/recipe.yaml`)}, path: ${JSON.stringify(`${dir}/best.pt`)}}, output: ${x.weight.trim() === "" ? 1 : Number(x.weight)}}`);
  return out;
}

export function useTeachers(on: boolean) {
  const jobs = useQuery({ queryKey: ["jobs", "train-done"], queryFn: () => api.jobs({ status: ["done"], limit: 200 }), enabled: on });
  return (jobs.data?.jobs ?? []).filter((j) => j.kind === "train");
}

export function FineTune({ value, onChange, teachers, own }: { value: Tuning; onChange: (t: Tuning) => void; teachers: { id: number; name: string }[]; own: boolean }) {
  const { t } = useTranslation();
  const row = "flex flex-wrap items-center gap-2 text-sm";
  return (
    <details className="rounded-lg border border-line2 px-3 py-2">
      <summary className="cursor-pointer text-[13px] text-muted">{t("ft.title")}{(value.rank || value.teacher) && <span className="text-accent"> · {[value.rank && "LoRA", value.teacher && t("ft.distil")].filter(Boolean).join(" + ")}</span>}</summary>
      <div className="mt-3 flex flex-col gap-3">
        <div>
          <label className={row}>{t("ft.rank")}<input type="number" min={1} max={512} placeholder={t("ft.off")} className={`${compactCls} w-24`} value={value.rank} onChange={(e) => onChange({ ...value, rank: e.target.value })} /></label>
          <p className="mt-1 mb-0 text-xs text-muted">{t("ft.lora_what")}</p>
        </div>
        {!own && <div>
          <div className={row}>
            <label className="flex min-w-0 flex-1 items-center gap-2"><span className="shrink-0">{t("ft.teacher")}</span>
              <select className={`${compactCls} min-w-0 flex-1`} value={value.teacher} onChange={(e) => onChange({ ...value, teacher: e.target.value })}>
                <option value="">{t(teachers.length ? "ft.none" : "ft.no_teachers")}</option>
                {teachers.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}
              </select></label>
            {value.teacher && <label className="flex items-center gap-2">{t("ft.weight")}<input type="number" min={0} step={0.1} className={`${compactCls} w-20`} value={value.weight} onChange={(e) => onChange({ ...value, weight: e.target.value })} /></label>}
          </div>
          <p className="mt-1 mb-0 text-xs text-muted">{t("ft.distil_what")}</p>
        </div>}
      </div>
    </details>
  );
}
