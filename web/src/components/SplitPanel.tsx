import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { ann, type GroupBy, type SplitPart } from "../lib/annotate";
import { Modal } from "./Modal";
import { Button, Card, ErrorBox, Field, Loading, inputCls } from "./ui";

const PARTS: (SplitPart | "auto")[] = ["train", "val", "test", "auto"];
const useSplit = (id: number, by: GroupBy = "", enabled = true) =>
  useQuery({ queryKey: ["ann", "split", id, by], queryFn: () => ann.split(id, by), enabled });

/** How many items are fixed for training, validation and test; the others are divided by each snapshot. */
export function SplitCard({ id }: { id: number }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const { data } = useSplit(id);
  return (
    <Card title={t("split.title")} extra={<button type="button" className="text-[13px] text-accent hover:underline" onClick={() => setOpen(true)}>{t("split.edit")}</button>}>
      {!data ? <Loading /> : (
        <dl className="m-0 grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 text-sm" data-testid="split">
          {PARTS.filter((p) => p === "auto" || data[p]).map((p) => (
            <div key={p} className="contents"><dt className="text-muted">{t(`split.${p}`)}</dt><dd className="m-0 font-mono">{data[p]}</dd></div>
          ))}
        </dl>
      )}
      <p className="mb-0 mt-2 text-xs text-muted">{t(data && data.auto < data.train + data.val + data.test + data.auto ? "split.fixed_hint" : "split.auto_hint")}</p>
      {open && <SplitDialog id={id} onClose={() => setOpen(false)} />}
    </Card>
  );
}

/** Fix the part, or the group, of the items whose name contains a text. */
function SplitDialog({ id, onClose }: { id: number; onClose: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const [part, setPart] = useState<SplitPart | "auto" | "keep">("test");
  const [group, setGroup] = useState("");
  const [grouping, setGrouping] = useState(false);
  const found = useQuery({ queryKey: ["ann", "items", id, "split", q], queryFn: () => ann.items(id, { q: q || undefined, limit: 1000 }) });
  const n = found.data?.items.length ?? 0;
  const run = useMutation({
    mutationFn: () => ann.setSplit(id, { q: q || undefined, ...(part === "keep" ? {} : { split: part === "auto" ? "" : part }), ...(grouping ? { group } : {}) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["ann"] }),
  });
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose(); }} title={t("split.title")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        <p className="m-0 text-[13px] text-muted">{t("split.explain")}</p>
        <Field label={t("split.name")} htmlFor="sp-q" hint={found.data ? t(q ? "split.matches" : "split.matches_all", { n: found.data.next ? `${n}+` : n }) : undefined}>
          <input id="sp-q" value={q} onChange={(e) => { setQ(e.target.value); run.reset(); }} placeholder="cam3" className={inputCls} />
        </Field>
        <Field label={t("split.part")} htmlFor="sp-part">
          <select id="sp-part" value={part} onChange={(e) => setPart(e.target.value as typeof part)} className={inputCls}>
            {[...PARTS, "keep" as const].map((p) => <option key={p} value={p}>{t(`split.${p}`)}</option>)}
          </select>
        </Field>
        <label className="flex items-start gap-2 text-sm">
          <input type="checkbox" checked={grouping} onChange={(e) => setGrouping(e.target.checked)} className="mt-0.5" />
          <span>{t("split.grouping")}<span className="block text-xs text-muted">{t("split.grouping_hint")}</span></span>
        </label>
        {grouping && <Field label={t("split.group")} htmlFor="sp-group" hint={t("split.group_hint")}><input id="sp-group" value={group} onChange={(e) => setGroup(e.target.value)} className={inputCls} /></Field>}
        {run.data && <p role="status" className="m-0 text-sm text-accent">{t("split.changed", { count: run.data.changed })}</p>}
        {run.error && <ErrorBox error={run.error} />}
        <div className="flex justify-end"><Button type="submit" variant="primary" disabled={run.isPending || !n || (part === "keep" && !grouping)}>{t("split.apply")}</Button></div>
      </form>
    </Modal>
  );
}

/** The shares of a new snapshot, and what must stay together. ``single``: the task has no test part of its own. */
export function SplitFields({ id, val, onVal, test, onTest, by, onBy, single = false, groups = true, min = 0 }: {
  id: number; val: number; onVal: (v: number) => void; test: number; onTest: (v: number) => void; by: GroupBy; onBy: (v: GroupBy) => void;
  single?: boolean; groups?: boolean; min?: number;
}) {
  const { t } = useTranslation();
  const info = useSplit(id, by, groups);
  const fixed = info.data ? info.data.train + info.data.val + info.data.test : 0;
  const total = fixed + (info.data?.auto ?? 0);
  return (
    <>
      <div className={single ? "" : "grid grid-cols-2 gap-4"}>
        <Field label={`${t("data.val_fraction")} ${Math.round(val * 100)}%`} htmlFor="tr-val">
          <input id="tr-val" type="range" min={min} max={0.5} step={0.05} value={val} onChange={(e) => onVal(Number(e.target.value))} />
        </Field>
        {!single && (
          <Field label={`${t("split.test_fraction")} ${Math.round(test * 100)}%`} htmlFor="tr-test">
            <input id="tr-test" type="range" min={0} max={0.4} step={0.05} value={test} onChange={(e) => onTest(Number(e.target.value))} />
          </Field>
        )}
      </div>
      <p className="-mt-2 mb-0 text-xs text-muted">{t(single ? "split.keeps" : "split.test_hint")}</p>
      {groups && (
        <Field label={t("split.by")} htmlFor="tr-by" hint={by && info.data ? <span className={info.data.groups < 2 ? "text-gold" : ""} data-testid="groups">{t(info.data.groups < 2 ? "split.one_group" : "split.groups", { n: info.data.groups, total })}{info.data.largest.length > 0 && ` ${t("split.largest", { list: info.data.largest.map((g) => `${g.name} (${g.items})`).join(", ") })}`}</span> : t("split.by_hint")}>
          <select id="tr-by" value={by} onChange={(e) => onBy(e.target.value as GroupBy)} className={inputCls}>
            {(["", "name", "folder"] as const).map((g) => <option key={g} value={g}>{t(`split.by_${g || "none"}`)}</option>)}
          </select>
        </Field>
      )}
      {groups && fixed > 0 && <p className="m-0 text-xs text-muted" data-testid="fixed">{t("split.has_fixed", { train: info.data!.train, val: info.data!.val, test: info.data!.test })}</p>}
    </>
  );
}
