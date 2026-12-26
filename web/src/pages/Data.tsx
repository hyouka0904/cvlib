import * as Dialog from "@radix-ui/react-dialog";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import { IconX } from "../components/icons";
import { Button, Card, Empty, ErrorBox, Field, Loading, PageHeader, inputCls, textareaCls } from "../components/ui";
import { SceneList } from "../components/SceneList";
import { SkeletonEditor } from "../components/SkeletonEditor";
import { about, ann, oneClass, parseNames, type ProjectTask } from "../lib/annotate";
import type { Skeleton } from "../lib/keypoints";

export function Data() {
  const { t } = useTranslation();
  const projects = useQuery({ queryKey: ["ann", "projects"], queryFn: ann.projects });
  const [open, setOpen] = useState(false);
  return (
    <>
      <PageHeader title={t("data.title")} subtitle={t("data.subtitle")}>
        <Button variant="primary" onClick={() => setOpen(true)}>{t("data.new_project")}</Button>
      </PageHeader>
      {projects.isLoading && <Loading />}
      {projects.error && <ErrorBox error={projects.error} onRetry={() => projects.refetch()} />}
      {projects.data && !projects.data.length && (
        <Card><Empty><div className="mb-2 text-text">{t("data.empty")}</div><div>{t("data.empty_hint")}</div></Empty></Card>
      )}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {projects.data?.map((p) => (
          <Card key={p.id} title={p.name} extra={<span className="text-muted">{t("data.n_files", { count: p.items ?? 0 })}</span>}>
            <div className="mb-2 text-xs text-muted" data-testid="project-task">{t(`data.task_${p.task ?? "detect"}`)}</div>
            {p.task === "keypoint" && p.labels[0]?.skeleton && (
              <div className="mb-2 text-xs text-muted" data-testid="project-skeleton">
                {t("data.skeleton_summary", { count: p.labels[0].skeleton.keypoints.length, names: p.labels[0].skeleton.keypoints.slice(0, 6).join(", ") })}
              </div>
            )}
            <div className="mb-3 flex flex-wrap gap-1.5">
              {oneClass(p.task) && p.tags.slice(0, 12).map((c) => (
                <span key={c.id} className="inline-flex items-center gap-1.5 rounded-md bg-inner px-2 py-0.5 text-xs">
                  <span className="h-2 w-2 rounded-full" style={{ background: c.color }} />{c.name}
                </span>
              ))}
              {oneClass(p.task) && !p.tags.length && <span className="text-xs text-muted">{t("data.no_classes")}</span>}
              {!oneClass(p.task) && p.labels.slice(0, 12).map((lb) => (
                <span key={lb.id} className="inline-flex items-center gap-1.5 rounded-md bg-inner px-2 py-0.5 text-xs">
                  <span className="h-2 w-2 rounded-full" style={{ background: lb.color }} />{lb.name}
                </span>
              ))}
              {!oneClass(p.task) && p.labels.length > 12 && <span className="text-xs text-muted">+{p.labels.length - 12}</span>}
              {!oneClass(p.task) && p.task !== "vos" && !p.labels.length && <span className="text-xs text-muted">{t("data.no_labels")}</span>}
            </div>
            <ul className="m-0 flex list-none flex-col gap-1 p-0">
              {p.datasets?.map((d) => (
                <li key={d.id}>
                  <Link to={`/data/${d.id}`} className="flex h-10 items-center rounded-lg px-3 text-sm text-text no-underline hover:bg-hover">
                    {d.name}<span className="ml-auto text-xs text-accent">{t("data.open")} →</span>
                  </Link>
                </li>
              ))}
            </ul>
            <AddDataset projectId={p.id} />
          </Card>
        ))}
      </div>
      <SceneList />
      <NewProjectDialog open={open} onOpenChange={setOpen} />
    </>
  );
}

function AddDataset({ projectId }: { projectId: number }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const add = useMutation({
    mutationFn: () => ann.createDataset(projectId, name.trim()),
    onSuccess: () => { setName(""); qc.invalidateQueries({ queryKey: ["ann", "projects"] }); },
  });
  return (
    <form className="mt-2 flex gap-2" onSubmit={(e) => { e.preventDefault(); if (name.trim()) add.mutate(); }}>
      <input value={name} onChange={(e) => setName(e.target.value)} placeholder={t("data.new_dataset")} aria-label={t("data.new_dataset")} className={inputCls} />
      <Button type="submit" disabled={!name.trim() || add.isPending}>{t("common.add")}</Button>
    </form>
  );
}

function NewProjectDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [labels, setLabels] = useState("");
  const [tags, setTags] = useState("");
  const [stuff, setStuff] = useState("");
  const [task, setTask] = useState<ProjectTask>("detect");
  const [skeleton, setSkeleton] = useState<Skeleton>({ keypoints: [], edges: [], flip_pairs: [] });
  const [skErrors, setSkErrors] = useState<string[]>([]);
  // a segmentation project starts with a background class: unlabelled pixels are not background
  const pickTask = (k: ProjectTask) => {
    setTask(k);
    if (k === "semantic_seg" && !labels.trim()) setLabels("background");
    if (k !== "semantic_seg" && labels.trim() === "background") setLabels("");
    if (k === "anomaly" && !labels.trim()) setLabels("defect");
    if (k !== "anomaly" && labels.trim() === "defect") setLabels("");
  };
  const kptBlocked = task === "keypoint" && (skErrors.length > 0 || !skeleton.keypoints.length || parseNames(labels).length !== 1);
  const named = task !== "ocr" && task !== "vos"; // texts have one label, objects in videos have numbers
  const things = parseNames(labels), stuffNames = parseNames(stuff).filter((n) => !things.includes(n));
  const create = useMutation({
    mutationFn: () => ann.createProject(oneClass(task)
      ? { name: name.trim(), labels: [], tags: parseNames(labels), task, dataset: "default" }
      : task === "semantic_seg"
        ? { name: name.trim(), labels: parseNames(labels), tags: [], task, dataset: "default" }
        : task === "keypoint"
          ? { name: name.trim(), labels: [{ name: parseNames(labels)[0], skeleton: { ...skeleton, name: parseNames(labels)[0] } }], tags: [], task, dataset: "default" }
        : task === "panoptic"
          ? { name: name.trim(), labels: [...things.map((n) => ({ name: n, isthing: true })), ...stuffNames.map((n) => ({ name: n, isthing: false }))], tags: [], task, dataset: "default" }
        : { name: name.trim(), labels: named ? things : [], tags: task === "detect" || task === "rotated" ? parseNames(tags) : [], task, dataset: "default" }),
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ["ann", "projects"] });
      onOpenChange(false);
      setName(""); setLabels(""); setStuff(""); setTags(""); setTask("detect");
      if (p.datasets?.[0]) navigate(`/data/${p.datasets[0].id}`);
    },
  });
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-20 bg-black/50" />
        <Dialog.Content aria-describedby={undefined} className="fixed top-1/2 left-1/2 z-30 max-h-[90vh] w-[min(760px,calc(100vw-24px))] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-[14px] border border-line bg-panel p-6 shadow-2xl">
          <div className="mb-4 flex items-center">
            <Dialog.Title className="m-0 text-lg font-bold">{t("data.new_project")}</Dialog.Title>
            <Dialog.Close aria-label={t("common.close")} className="ml-auto rounded-lg p-2 text-muted hover:bg-hover"><IconX /></Dialog.Close>
          </div>
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
            <Field label={t("data.project_name")} htmlFor="pj-name">
              <input id="pj-name" required value={name} onChange={(e) => setName(e.target.value)} className={inputCls} />
            </Field>
            <fieldset className="m-0 grid grid-cols-1 gap-2 border-0 p-0 sm:grid-cols-2">
              <legend className="mb-1.5 text-sm font-semibold">{t("data.task")}</legend>
              {(["detect", "rotated", "classify", "semantic_seg", "panoptic", "keypoint", "ocr", "anomaly", "video", "vos", "action"] as const).map((k) => (
                <label key={k} className="flex cursor-pointer items-start gap-2 rounded-lg border border-line p-2.5 text-sm has-[:checked]:border-accent">
                  <input type="radio" name="pj-task" value={k} checked={task === k} onChange={() => pickTask(k)} className="mt-0.5" />
                  <span><span className="font-semibold">{t(`data.task_${k}`)}</span><span className="block text-xs text-muted">{t(`data.task_${k}_hint`)}</span></span>
                </label>
              ))}
            </fieldset>
            {task === "keypoint" ? (
              <>
                <Field label={t("data.kpt_category")} hint={t("data.kpt_category_hint")} htmlFor="pj-labels">
                  <input id="pj-labels" value={labels} onChange={(e) => setLabels(e.target.value)} placeholder="person" className={inputCls} />
                </Field>
                <SkeletonEditor value={skeleton} onChange={(sk, errs) => { setSkeleton(sk); setSkErrors(errs); }} idPrefix="pj-sk" />
                {skErrors.length > 0 && <ul role="alert" className="m-0 list-disc pl-5 text-xs text-red">{skErrors.map((e) => <li key={e}>{e}</li>)}</ul>}
              </>
            ) : named && (
              <Field label={t(task === "detect" || task === "rotated" ? "data.labels" : task === "anomaly" ? "data.defects" : task === "panoptic" ? "data.things" : "data.classes")} hint={t(task === "anomaly" ? "data.defects_hint" : task === "panoptic" ? "data.things_hint" : task === "action" ? "act.classes_hint" : oneClass(task) ? "data.classes_hint" : task === "semantic_seg" ? "data.seg_classes_hint" : "data.labels_hint", about(task))} htmlFor="pj-labels">
                <textarea id="pj-labels" value={labels} onChange={(e) => setLabels(e.target.value)} placeholder={task === "action" ? "wave, sit_down, stand_up" : task === "video" ? "run, jump, sit" : task === "classify" ? "cat, dog, bird" : task === "semantic_seg" ? "background, road, car" : task === "anomaly" ? "scratch, dent" : task === "rotated" ? "plane, ship" : "car, person, bike"} className={textareaCls} />
              </Field>
            )}
            {task === "semantic_seg" && things.length > 0 && !things.some((n) => /^(background|背景)$/i.test(n)) && (
              <p role="status" className="m-0 text-[13px] text-gold">{t("data.no_background")} <button type="button" className="text-accent underline" onClick={() => setLabels(["background", ...things].join(", "))}>{t("data.add_background")}</button></p>
            )}
            {task === "panoptic" && (
              <Field label={t("data.stuff")} hint={t("data.stuff_hint")} htmlFor="pj-stuff">
                <textarea id="pj-stuff" value={stuff} onChange={(e) => setStuff(e.target.value)} placeholder="sky, road, grass" className={textareaCls} />
              </Field>
            )}
            {(task === "detect" || task === "rotated") && (
              <Field label={t("data.tags")} hint={t("data.tags_hint")} htmlFor="pj-tags">
                <input id="pj-tags" value={tags} onChange={(e) => setTags(e.target.value)} placeholder="night, rain" className={inputCls} />
              </Field>
            )}
            {create.error && <ErrorBox error={create.error} />}
            <div className="flex justify-end gap-2">
              <Dialog.Close asChild><Button variant="ghost">{t("common.cancel")}</Button></Dialog.Close>
              <Button type="submit" variant="primary" disabled={!name.trim() || create.isPending || kptBlocked || (task === "panoptic" && !things.length && !stuffNames.length)}>{t("common.create")}</Button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
