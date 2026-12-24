import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";

import { analysisApi } from "../lib/analysis";
import { Browse } from "./Browse";
import { useTeachers } from "./FineTune";
import { Modal } from "./Modal";
import { Button, ErrorBox, Field, inputCls } from "./ui";

/** What to look at: a data set of the annotation pages, or the training and validation data of a recipe. */
export type ExploreSource = { dataset: number } | { recipe: string; set: string[] };

export function ExploreDialog({ source, name, onClose }: { source: ExploreSource; name: string; onClose: () => void }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const models = useTeachers(true);
  const [features, setFeatures] = useState("pixels");
  const [pool, setPool] = useState("");
  const [like, setLike] = useState("");
  const [suggest, setSuggest] = useState("20");
  const [limit, setLimit] = useState("");
  const add = useMutation({
    mutationFn: () => {
      const job = features.startsWith("job:") ? [Number(features.slice(4))] : [];
      return analysisApi.add({ analysis: "explore", jobs: job, options: {
        ...source, suggest: Number(suggest) || 0, ...(job.length ? {} : { features }), ...(pool.trim() ? { pool: pool.trim() } : {}),
        ...(like.trim() ? { like: like.trim() } : {}), ...(limit.trim() ? { limit: Number(limit) } : {}) } });
    },
    onSuccess: (job) => { void qc.invalidateQueries({ queryKey: ["jobs"] }); onClose(); navigate(`/experiments/${job.id}`); },
  });
  return (
    <Modal open onOpenChange={(o) => !o && onClose()} title={t("ex.dialog", { name })}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); e.stopPropagation(); add.mutate(); }}>
        <p className="m-0 text-sm text-muted">{t("ex.what")}</p>
        <Field label={t("ex.by")} htmlFor="ex-features" hint={t("ex.by_hint")}>
          <select id="ex-features" className={inputCls} value={features} onChange={(e) => setFeatures(e.target.value)}>
            <option value="pixels">{t("ex.f_pixels")}</option><option value="dinov2">{t("ex.f_dinov2")}</option>
            {models.length > 0 && <optgroup label={t("ex.own_model")}>{models.map((j) => <option key={j.id} value={`job:${j.id}`}>#{j.id} {j.name}</option>)}</optgroup>}
          </select>
        </Field>
        {!("dataset" in source) && <Field label={t("ex.pool")} htmlFor="ex-pool" hint={t("ex.pool_hint")}><div className="flex gap-2"><input id="ex-pool" className={`${inputCls} font-mono`} value={pool} onChange={(e) => setPool(e.target.value)} /><Browse kind="folder" value={pool} onPick={setPool} className="!h-10" /></div></Field>}
        <Field label={t("ex.like_file")} htmlFor="ex-like" hint={t("ex.like_hint")}><div className="flex gap-2"><input id="ex-like" className={`${inputCls} font-mono`} value={like} onChange={(e) => setLike(e.target.value)} /><Browse kind="image" onPick={setLike} className="!h-10" /></div></Field>
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label={t("ex.suggest")} htmlFor="ex-suggest"><input id="ex-suggest" type="number" min={0} max={1000} className={inputCls} value={suggest} onChange={(e) => setSuggest(e.target.value)} /></Field>
          <Field label={t("ex.limit")} htmlFor="ex-limit" hint={t("ex.limit_hint")}><input id="ex-limit" type="number" min={2} className={inputCls} value={limit} onChange={(e) => setLimit(e.target.value)} /></Field>
        </div>
        {add.error && <ErrorBox error={add.error} />}
        <div className="flex justify-end gap-2">
          <Button type="button" onClick={onClose}>{t("common.cancel")}</Button>
          <Button type="submit" variant="primary" disabled={add.isPending}>{t(add.isPending ? "exp.submitting" : "exp.submit")}</Button>
        </div>
      </form>
    </Modal>
  );
}
