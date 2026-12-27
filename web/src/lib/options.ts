// What the server offers for each kind of project and of external model (cvlib/projects.py, cvlib/external/spec.py).
// Nothing of this is known here: a new format or recipe needs no change of the interface.
import { useQuery } from "@tanstack/react-query";

import { request } from "./http";

export interface TaskOptions {
  import_formats: string[]; export_formats: string[]; // the usual one first
  train_tasks: string[]; prelabel_tasks: string[]; // tasks of the recipes that train on, or pre-label, such a project
  train_recipe: string | null; prelabel_recipe: string | null; // the first to try
  own_model_only: boolean; // only a model trained on the project's classes can pre-label it
  analyze: boolean; // the errors of a model can be analysed
  readiness: boolean; // the statistics list what a snapshot uses and leaves out
}
export interface ProjectOptions { tasks: Record<string, TaskOptions>; practice: { project: string; recipe: string }; close_weights: Record<string, string> }
export interface ExternalOption { runs: boolean; formats: string[]; nms: boolean; resize: string[] }

const fixed = { staleTime: Infinity, gcTime: Infinity }; // they change with the version of the server only
export const useProjectOptions = () => useQuery({ queryKey: ["project-options"], queryFn: () => request<ProjectOptions>("/annotate/options"), ...fixed });
export const useExternalOptions = (enabled: boolean) => useQuery({ queryKey: ["external-options"], queryFn: () => request<Record<string, ExternalOption>>("/external/options"), enabled, ...fixed });

/** Whether a recipe of ``recipeTask`` can pre-label (or, with ``training``, train on) a project. */
export const fitsProject = (recipeTask: string | undefined | null, o: TaskOptions, training = false): boolean =>
  (training ? o.train_tasks : o.prelabel_tasks).includes(recipeTask ?? "detect");
