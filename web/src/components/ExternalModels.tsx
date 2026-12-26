// Models from outside cvlib: their results, and the form that evaluates a prediction file or an ONNX file.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { api, type ExternalBody, type ExternalData, type FileKind } from "../lib/api";
import { fmtParams } from "../lib/format";
import { Browse } from "./Browse";
import { Modal } from "./Modal";
import { Button, Card, Empty, ErrorBox, Field, Loading, Tag, inputCls, textareaCls } from "./ui";

const TASKS = ["detect", "instance_seg", "classify", "semantic_seg", "keypoint", "novel_view", "shape"] as const;
type Task = (typeof TASKS)[number];
const BOXES = ["yolo", "yolo_obj", "boxes_scores", "detr", "boxes_scores_labels", "detections"];
const FORMATS: Record<Task, string[]> = { detect: BOXES, instance_seg: BOXES, classify: [], semantic_seg: [], keypoint: ["heatmap", "points", "simcc"], novel_view: [], shape: [] };
const RESIZE: Record<Task, string[]> = {
  detect: ["letterbox_center", "letterbox", "stretch"], instance_seg: ["letterbox_center", "letterbox", "stretch"],
  classify: ["center_crop", "stretch"], semantic_seg: ["stretch", "letterbox"], keypoint: [], novel_view: [], shape: [],
};
const PIXELS = { unit: { divide: 255 }, raw: { divide: 1 }, imagenet: { divide: 255, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] } };
type Pixels = keyof typeof PIXELS;
const SPACE: readonly string[] = ["novel_view", "shape"]; // scored without a model that runs here

export interface ExternalForm {
  source: "predictions" | "onnx"; task: Task; name: string; file: string; data: string; // index in the list, or "other"
  ann: string; images: string; classes: string; labels: "" | "id" | "index"; empty: boolean; own: boolean;
  size: string; resize: string; color: "rgb" | "bgr"; pixels: Pixels; format: string; activation: string; nms: string; limit: string;
  order: boolean; ssim: string; lpips: string; points: string; threshold: string; unit: string; align: string;
}

const EMPTY: ExternalForm = {
  source: "predictions", task: "detect", name: "", file: "", data: "", ann: "", images: "", classes: "", labels: "", empty: false, own: true,
  size: "", resize: "", color: "rgb", pixels: "unit", format: "", activation: "", nms: "", limit: "",
  order: false, ssim: "valid", lpips: "vgg", points: "100000", threshold: "", unit: "", align: "none",
};

/** The description (docs/features/external-models.md) a filled form stands for. */
export function externalBody(f: ExternalForm, known: ExternalData | undefined): ExternalBody {
  const onnx = f.source === "onnx";
  const names = f.classes.split("\n").map((s) => s.trim());
  while (names.length && !names[names.length - 1]) names.pop();
  const size = f.size.split(/[x×, ]+/).filter(Boolean).map(Number);
  const spec: Record<string, unknown> = {
    task: f.task, name: f.name.trim() || f.file.split(/[\\/]/).filter(Boolean).pop()?.replace(/\.[^.]+$/, "") || "model",
    data: known ? known.data : f.task === "novel_view" ? { scene: f.ann.trim() } : f.task === "shape" ? { shape: f.ann.trim() } : f.ann.toLowerCase().endsWith(".json") ? { ann_file: f.ann, ...(f.images ? { img_dir: f.images } : {}) } : { root: f.ann },
    [f.source]: f.file.trim(),
  };
  if (f.task === "novel_view") spec.views = { order: f.order, ssim: f.ssim, lpips: f.lpips };
  if (f.task === "shape") spec.shape = { points: Number(f.points), ...(f.threshold ? { threshold: Number(f.threshold) } : {}), align: f.align, ...(f.unit.trim() ? { unit: f.unit.trim() } : {}) };
  if (SPACE.includes(f.task)) return { spec, limit: null };
  if (names.length) spec.classes = names.map((n) => (n && n !== "-" ? n : null));
  if (f.labels) spec.labels = f.labels;
  if (f.empty && !onnx) spec.allow_empty = true;
  if (onnx && !f.own) {
    spec.input = { ...(size.length ? { size: size.length > 1 ? size.slice(0, 2) : size[0] } : {}), ...(f.resize && RESIZE[f.task].includes(f.resize) ? { resize: f.resize } : {}), color: f.color, ...PIXELS[f.pixels] };
    const output = { ...(FORMATS[f.task].includes(f.format) ? { format: f.format } : {}), ...(f.activation ? { activation: f.activation } : {}), ...(f.nms && FORMATS[f.task] === BOXES ? { nms: Number(f.nms) } : {}) };
    if (Object.keys(output).length) spec.output = output;
  }
  return { spec, limit: onnx && f.limit ? Number(f.limit) : null };
}

function Choice<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="flex gap-1 rounded-[10px] bg-inner p-1">
      {options.map(([v, text]) => (
        <button key={v} type="button" role="radio" aria-checked={v === value} onClick={() => onChange(v)}
          className={clsx("min-h-9 flex-1 rounded-lg px-2 text-sm", v === value ? "bg-panel text-text shadow" : "text-muted")}>{text}</button>
      ))}
    </div>
  );
}

export function ExternalDialog({ open, onOpenChange, task }: { open: boolean; onOpenChange: (o: boolean) => void; task?: Task }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [f, setForm] = useState<ExternalForm>(task ? { ...EMPTY, task } : EMPTY);
  const sets = useQuery({ queryKey: ["external-data"], queryFn: api.externalData, enabled: open });
  const own = (sets.data ?? []).filter((d) => d.task === f.task);
  const pick = f.data === "" ? (own.length ? "0" : "other") : f.data;
  const known = pick === "other" ? undefined : own[Number(pick)];
  const body = () => externalBody(f, known);
  const check = useMutation({ mutationFn: () => api.checkExternal(body()) });
  const add = useMutation({
    mutationFn: () => api.addExternal(body()),
    onSuccess: (job) => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      onOpenChange(false);
      setForm(EMPTY);
      navigate(`/experiments/${job.id}`);
    },
  });
  const set = (change: Partial<ExternalForm>) => { setForm((old) => ({ ...old, ...change })); check.reset(); add.reset(); };
  const onnx = f.source === "onnx", space = SPACE.includes(f.task);
  const badLimit = onnx && f.limit !== "" && !(Number.isInteger(Number(f.limit)) && Number(f.limit) >= 1);
  const ready = f.file.trim() !== "" && (known !== undefined || f.ann.trim() !== "") && !badLimit && !add.isPending && !check.isPending;
  const path = (id: string, key: "file" | "ann" | "images", label: string, kind: FileKind, orFolder = false, hint?: string) => (
    <Field label={label} htmlFor={id} hint={hint}>
      <div className="flex gap-2">
        <input id={id} className={clsx(inputCls, "min-w-0 font-mono")} spellCheck={false} value={f[key]} onChange={(e) => set({ [key]: e.target.value })} />
        <Browse kind={kind} orFolder={orFolder} value={f[key]} onPick={(p) => set({ [key]: p })} className="h-10" />
      </div>
    </Field>
  );
  const select = (id: string, key: "labels" | "resize" | "color" | "pixels" | "format" | "activation" | "ssim" | "lpips" | "align", label: string, options: [string, ReactNode][], hint?: string) => (
    <Field label={label} htmlFor={id} hint={hint}>
      <select id={id} className={inputCls} value={f[key]} onChange={(e) => set({ [key]: e.target.value } as Partial<ExternalForm>)}>
        {options.map(([v, text]) => <option key={v} value={v}>{text}</option>)}
      </select>
    </Field>
  );
  const plain = (v: string): [string, string] => [v, v];
  return (
    <Modal open={open} onOpenChange={onOpenChange} title={t("ext.add")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (ready) add.mutate(); }}>
        <Choice label={t("ext.source")} value={f.source} options={[["predictions", t("ext.predictions")], ["onnx", t("ext.onnx")]]} onChange={(source) => set({ source, file: "", ...(source === "onnx" && space ? { task: "detect", data: "", ann: "" } : {}) })} />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Field label={t("ext.task")} htmlFor="ex-task">
            <select id="ex-task" className={inputCls} value={f.task} onChange={(e) => set({ task: e.target.value as Task, data: "", format: "", resize: "", pixels: "unit" })}>
              {TASKS.filter((k) => !onnx || !SPACE.includes(k)).map((k) => <option key={k} value={k}>{t(`task.${k}`)}</option>)}
            </select>
          </Field>
          <Field label={t("exp.name")} htmlFor="ex-name"><input id="ex-name" className={inputCls} maxLength={120} value={f.name} onChange={(e) => set({ name: e.target.value })} /></Field>
        </div>
        {onnx ? path("ex-file", "file", t("ext.onnx_file"), "onnx")
          : path("ex-file", "file", t("ext.result_file"), f.task === "semantic_seg" || f.task === "novel_view" ? "folder" : f.task === "shape" ? "shape" : "results", f.task === "shape", t(`ext.format_${f.task}`))}
        <Field label={t("ext.data")} htmlFor="ex-data" hint={t("ext.data_hint")}>
          <select id="ex-data" className={inputCls} value={pick} onChange={(e) => set({ data: e.target.value })}>
            {own.map((d, i) => <option key={i} value={String(i)}>{d.label}{d.source === "snapshot" ? ` (${t("ext.own_data")})` : ""}</option>)}
            <option value="other">{t("ext.other_data")}</option>
          </select>
        </Field>
        {!known && space && path("ex-ann", "ann", t(`ext.ref_${f.task}`), f.task === "shape" ? "shape" : "data", f.task === "shape", t(`ext.ref_${f.task}_hint`))}
        {f.task === "novel_view" && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {select("ex-ssim", "ssim", "SSIM", [["valid", t("ext.ssim_valid")], ["padded", t("ext.ssim_padded")]])}
            {select("ex-lpips", "lpips", "LPIPS", [["vgg", "VGG"], ["alex", "AlexNet"], ["none", t("ext.lpips_none")]], t("ext.lpips_hint"))}
            <label className="flex items-center gap-2 text-sm sm:col-span-2"><input type="checkbox" checked={f.order} onChange={(e) => set({ order: e.target.checked })} />{t("ext.order")}</label>
          </div>
        )}
        {f.task === "shape" && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <Field label={t("ext.threshold")} hint={t("ext.threshold_hint")} htmlFor="ex-threshold"><input id="ex-threshold" type="number" min={0} step="any" className={inputCls} value={f.threshold} onChange={(e) => set({ threshold: e.target.value })} /></Field>
            <Field label={t("scene.unit")} hint={t("scene.unit_hint")} htmlFor="ex-unit"><input id="ex-unit" maxLength={20} className={inputCls} value={f.unit} placeholder="m" onChange={(e) => set({ unit: e.target.value })} /></Field>
            <Field label={t("ext.points")} htmlFor="ex-points"><input id="ex-points" type="number" min={100} max={5000000} required className={inputCls} value={f.points} onChange={(e) => set({ points: e.target.value })} /></Field>
            {select("ex-align", "align", t("ext.align"), [["none", t("ext.align_none")], ["rigid", t("ext.align_rigid")], ["similarity", t("ext.align_similarity")]])}
          </div>
        )}
        {!known && !space && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {path("ex-ann", "ann", t("ext.ann"), "data", f.task === "classify" || f.task === "semantic_seg")}
            {path("ex-images", "images", t("ext.images"), "folder")}
          </div>
        )}
        {onnx && (
          <Choice label={t("ext.written_by")} value={f.own ? "own" : "foreign"} options={[["own", t("ext.by_cvlib")], ["foreign", t("ext.by_tool")]]} onChange={(v) => set({ own: v === "own" })} />
        )}
        {onnx && !f.own && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <Field label={t("ext.size")} htmlFor="ex-size"><input id="ex-size" className={inputCls} value={f.size} placeholder={t("ext.size_ph")} onChange={(e) => set({ size: e.target.value })} /></Field>
            {RESIZE[f.task].length > 0 && select("ex-resize", "resize", t("ext.resize"), [["", t("ext.default")], ...RESIZE[f.task].map((v): [string, string] => [v, t(`ext.resize_${v}`)])])}
            {select("ex-color", "color", t("ext.color"), [["rgb", "RGB"], ["bgr", "BGR"]])}
            {select("ex-pixels", "pixels", t("ext.pixels"), (Object.keys(PIXELS) as Pixels[]).map((v) => [v, t(`ext.pixels_${v}`)]))}
            {FORMATS[f.task].length > 0 && select("ex-format", "format", t("ext.format"), [["", t("ext.default")], ...FORMATS[f.task].map((v): [string, string] => [v, t(`ext.out_${v}`)])])}
            {f.task !== "keypoint" && select("ex-act", "activation", t("ext.activation"), [["", t("ext.default")], plain("none"), plain("sigmoid"), plain("softmax")])}
            {FORMATS[f.task] === BOXES && <Field label={t("ext.nms")} htmlFor="ex-nms"><input id="ex-nms" type="number" min={0.01} max={1} step={0.01} className={inputCls} value={f.nms} onChange={(e) => set({ nms: e.target.value })} /></Field>}
          </div>
        )}
        {!space && <details>
          <summary className="cursor-pointer text-sm text-muted">{t("ext.more")}</summary>
          <div className="mt-3 flex flex-col gap-4">
            <Field label={t("ext.classes")} htmlFor="ex-classes" hint={t("ext.classes_hint")}>
              <textarea id="ex-classes" className={textareaCls} value={f.classes} onChange={(e) => set({ classes: e.target.value })} placeholder={"person\ncar\n-"} />
            </Field>
            {f.task !== "keypoint" && select("ex-labels", "labels", t("ext.labels"), [["", t("ext.default")], ["id", t("ext.labels_id")], ["index", t("ext.labels_index")]])}
            {!onnx && f.task !== "classify" && f.task !== "semantic_seg" && (
              <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.empty} onChange={(e) => set({ empty: e.target.checked })} />{t("ext.empty")}</label>
            )}
            {onnx && <Field label={t("ext.limit")} htmlFor="ex-limit" hint={t("ext.limit_hint")}><input id="ex-limit" type="number" min={1} className={inputCls} value={f.limit} onChange={(e) => set({ limit: e.target.value })} /></Field>}
          </div>
        </details>}
        {(add.error || check.error) && <ErrorBox error={add.error ?? check.error} />}
        {check.data && (
          <p role="status" className="m-0 text-sm text-accent">
            {t(space ? "ext.checked_space" : "ext.checked", { images: check.data.images, classes: check.data.classes.length, metric: check.data.metric })}
            {check.data.empty > 0 && <> {t("ext.checked_empty", { n: check.data.empty })}</>}
          </p>
        )}
        <div className="flex justify-end gap-3">
          <Button disabled={!ready} onClick={() => check.mutate()}>{check.isPending ? t("ext.checking") : t("ext.check")}</Button>
          <Button type="submit" variant="primary" disabled={!ready}>{add.isPending ? t("exp.submitting") : t("ext.queue")}</Button>
        </div>
      </form>
    </Modal>
  );
}

const cell = "border-b border-line px-2.5 py-2.5";

/** Results of external models. They stand apart from the reproduced papers and are never "verified". */
export function ExternalCard() {
  const { t } = useTranslation();
  const wanted = useSearchParams()[0].get("external"); // a link may ask for the dialog, with its task
  const [open, setOpen] = useState(!!wanted);
  const rows = useQuery({ queryKey: ["external"], queryFn: api.external });
  return (
    <Card title={t("ext.title")} extra={<Button onClick={() => setOpen(true)}>{t("ext.add")}</Button>}>
      <p className="mt-0 text-xs text-muted">{t("ext.hint")}</p>
      {rows.isLoading ? <Loading /> : rows.error ? <ErrorBox error={rows.error} onRetry={() => rows.refetch()} /> : !rows.data?.length ? <Empty>{t("ext.none")}</Empty> : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] border-separate border-spacing-0 text-sm">
            <thead><tr className="text-left text-xs tracking-wider text-muted">
              {[t("overview.model_col"), t("ext.task"), t("ext.score"), t("ext.data"), t("overview.params"), t("cmp.gflops"), t("cmp.latency"), t("cmp.input"), t("cmp.source")].map((h) => <th key={h} scope="col" className="border-b border-line px-2.5 py-3 font-medium">{h}</th>)}
            </tr></thead>
            <tbody>
              {rows.data.map((r, i) => {
                const value = r.metrics?.[r.metric];
                const info = r.external.info ?? {};
                const params = r.size?.params ?? info.params;
                const ms = r.speed?.latency_ms ?? info.latency_ms;
                const input = r.size?.input ?? info.input;
                return (
                  <tr key={r._job ?? r._file ?? i}>
                    <th scope="row" className={`${cell} text-left font-medium`}>{r._job != null ? <Link to={`/experiments/${r._job}`}>{r.name}</Link> : r.name} <Tag tone="blue">{t("ext.tag")}</Tag></th>
                    <td className={cell}>{t(`task.${r.task}`, { defaultValue: r.task })}</td>
                    <td className={`num ${cell}`}>{r.metric} {value == null ? "—" : (value * 100).toFixed(1)}</td>
                    <td className={`${cell} text-xs text-muted`}>{r.dataset} · {t("cmp.images", { n: r.images })}{r.trial && <> <Tag tone="gold">{t("cmp.trial")}</Tag></>}</td>
                    <td className={`num ${cell}`}>{params ? fmtParams(params) : "—"}</td>
                    <td className={`num ${cell}`}>{info.gflops ?? "—"}</td>
                    <td className={`num ${cell} text-muted`}>{ms ? `${ms.toFixed(1)} ms` : "—"}</td>
                    <td className={`num ${cell} text-muted`}>{Array.isArray(input) ? input.join("×") : input ?? "—"}</td>
                    <td className={`${cell} max-w-[220px] text-xs text-muted`}>{t(r.external.from === "onnx" ? "ext.onnx" : "ext.predictions")}{info.source && <div>{info.source}</div>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <ExternalDialog open={open} onOpenChange={setOpen} task={wanted && wanted in FORMATS ? (wanted as Task) : undefined} />
    </Card>
  );
}
