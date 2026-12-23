import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { Fragment } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";

import { useSteps } from "../components/FirstSteps";
import { IconMoon, IconSun } from "../components/icons";
import { InstallCard } from "../components/InstallCard";
import { useTour } from "../components/Tour";
import { Button, Card, PageHeader } from "../components/ui";
import { LANGS, setLang, type Lang } from "../i18n";
import { api } from "../lib/api";
import { useTheme } from "../lib/theme";

function Choice<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: string; icon?: React.ReactNode }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex gap-1 rounded-[10px] bg-inner p-1">
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} onClick={() => onChange(o.value)}
          className={clsx("flex h-10 items-center gap-2 rounded-lg px-4 text-sm", value === o.value ? "bg-panel text-text shadow" : "text-muted")}>
          {o.icon}{o.label}
        </button>
      ))}
    </div>
  );
}

export function Settings() {
  const { t, i18n } = useTranslation();
  const { theme, set } = useTheme();
  const startTour = useTour((s) => s.start);
  const showSteps = useSteps((s) => s.show);
  const navigate = useNavigate();
  const sys = useQuery({ queryKey: ["system"], queryFn: api.system });
  const s = sys.data;
  const rows: [string, string][] = s
    ? [
        [t("settings.version"), `cvlib ${s.version} · Python ${s.python} · PyTorch ${s.torch}${s.cuda ? ` · CUDA ${s.cuda}` : ""}`],
        [t("settings.home"), s.cvlib_home],
        [t("settings.scheduler"), s.scheduler.running ? t("settings.sched_on") : t("settings.sched_off")],
        [t("settings.gpus"), s.scheduler.gpus.length ? s.scheduler.gpus.join(", ") : "CPU"],
        [t("settings.reserved"), s.scheduler.reserved.length ? s.scheduler.reserved.join(", ") : t("common.none")],
        ["OS", s.platform],
      ]
    : [];
  return (
    <>
      <PageHeader title={t("settings.title")} />
      <Card title={t("settings.theme")}>
        <Choice label={t("settings.theme")} value={theme} onChange={set} options={[{ value: "dark", label: t("settings.dark"), icon: <IconMoon size={16} /> }, { value: "light", label: t("settings.light"), icon: <IconSun size={16} /> }]} />
      </Card>
      <Card title={t("settings.language")}>
        <Choice label={t("settings.language")} value={(i18n.language as Lang) ?? "en"} onChange={(v) => setLang(v)} options={(Object.keys(LANGS) as Lang[]).map((l) => ({ value: l, label: LANGS[l] }))} />
      </Card>
      <Card title={t("settings.tour")}>
        <div className="flex flex-wrap items-center gap-4">
          <p className="m-0 flex-1 text-sm text-muted">{t("settings.tour_hint")}</p>
          <Button onClick={startTour}>{t("settings.tour_start")}</Button>
          <Button onClick={() => { showSteps(); navigate("/"); }}>{t("settings.steps_show")}</Button>
        </div>
      </Card>
      <InstallCard />
      <Card title={t("settings.server")}>
        <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
          {rows.map(([k, v]) => <Fragment key={k}><dt className="text-muted">{k}</dt><dd className="m-0 break-all">{v}</dd></Fragment>)}
        </dl>
      </Card>
    </>
  );
}
