import { useTranslation } from "react-i18next";

import type { Recipe } from "../lib/api";

/** The options of a recipe list, grouped by task. */
export function RecipeOptions({ recipes, label = (r) => r.name }: { recipes: Recipe[]; label?: (r: Recipe) => string }) {
  const { t } = useTranslation();
  const groups = new Map<string, Recipe[]>();
  for (const r of recipes) groups.set(r.task ?? "other", [...(groups.get(r.task ?? "other") ?? []), r]);
  return [...groups].map(([task, rows]) => (
    <optgroup key={task} label={t(`task.${task}`, { defaultValue: task })}>
      {rows.map((r) => <option key={r.id} value={r.id}>{label(r)}</option>)}
    </optgroup>
  ));
}
