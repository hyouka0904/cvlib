import { useTranslation } from "react-i18next";

import type { Trial } from "../lib/api";
import { problemText } from "./OwnModules";

/** What one batch through a training showed (cvlib.engine.trial). */
export function TrialResult({ trial }: { trial: Trial }) {
  const { t } = useTranslation();
  const numbers = [...Object.entries(trial.losses), ...Object.entries(trial.metrics)];
  return (
    <div role={trial.ok ? "status" : "alert"} data-testid="trial" className={`rounded-lg border p-3 text-[13px] ${trial.ok ? "border-accent-line" : "border-red"}`}>
      <p className={`m-0 font-bold ${trial.ok ? "text-accent" : "text-red"}`}>{t(trial.ok ? "trial.ok" : "trial.bad")}</p>
      {trial.problems.map((p, i) => <p key={i} className="mt-1 mb-0 break-words">{problemText(p)}</p>)}
      {trial.notes.map((n, i) => <p key={i} className="mt-1 mb-0 break-words text-muted">{n}</p>)}
      {trial.steps.length > 0 && (
        <details className="mt-2 text-xs text-muted">
          <summary className="cursor-pointer">{t("trial.details")}</summary>
          <ul className="m-0 list-none p-0">
            {trial.steps.map((s) => <li key={s.name} className="break-words">{s.ok ? "✓" : "✗"} {s.name}{s.detail && `: ${s.detail}`}</li>)}
            {numbers.map(([k, v]) => <li key={k} className="num">{k} = {v == null ? "NaN" : Number(v.toPrecision(5))}</li>)}
          </ul>
        </details>
      )}
    </div>
  );
}
