import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import { ann, openCompared, type Agreement, type DatasetInfo, type Item } from "../lib/annotate";
import { annotator, nameList, setAnnotator } from "../lib/people";
import { Modal } from "./Modal";
import { Button, Card, ErrorBox, Field, Loading, inputCls } from "./ui";

export const usePeople = (id: number) => useQuery({ queryKey: ["ann", "people", id], queryFn: () => ann.people(id), staleTime: 0 });

/** Who labelled and reviewed an item, in the bar above it. */
export function ItemPeople({ item }: { item: Item }) {
  const { t } = useTranslation();
  const parts = [item.labeled_by && t("people.by", { name: item.labeled_by }), item.reviewed_by && t("people.reviewer", { name: item.reviewed_by })].filter(Boolean);
  return parts.length ? <span className="hidden max-w-56 truncate text-xs text-muted lg:inline" title={parts.join(" · ")} data-testid="item-people">{parts.join(" · ")}</span> : null;
}

/** Who I am, who has how much to do, and how well two people agree. */
export function PeopleCard({ d, files = d.items }: { d: DatasetInfo; files?: number }) {
  const { t } = useTranslation();
  const [me, setMe] = useState(annotator());
  const [dialog, setDialog] = useState<"assign" | "agree" | null>(null);
  const { data } = usePeople(d.id);
  const named = (data ?? []).filter((p) => p.name);
  const free = data?.find((p) => !p.name)?.assigned ?? 0;
  const keep = () => setMe(setAnnotator(me));
  return (
    <Card title={t("people.title")}>
      <Field label={t("people.me")} htmlFor="pp-me" hint={t("people.me_hint")}>
        <input id="pp-me" value={me} maxLength={60} onChange={(e) => setMe(e.target.value)} onBlur={keep} onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} placeholder={t("people.me_placeholder")} className={inputCls} />
      </Field>
      {named.length > 0 && (
        <table className="mt-3 w-full text-sm" data-testid="people">
          <thead><tr className="text-xs text-muted">{["name", "assigned", "labeled", "reviewed"].map((k) => <th key={k} className={k === "name" ? "text-left font-normal" : "text-right font-normal"}>{t(`people.${k}`)}</th>)}</tr></thead>
          <tbody>
            {named.map((p) => (
              <tr key={p.name}>
                <td className="max-w-28 truncate py-0.5" title={p.name}>{p.name}</td>
                <td className="text-right font-mono">{p.assigned ? `${p.finished}/${p.assigned}` : "–"}</td>
                <td className="text-right font-mono">{p.labeled || "–"}</td>
                <td className="text-right font-mono">{p.reviewed || "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {named.some((p) => p.assigned) && free > 0 && <p className="mb-0 mt-2 text-xs text-muted">{t("people.free", { n: free })}</p>}
      <div className="mt-3 flex gap-4 text-[13px]">
        <button type="button" className="text-accent hover:underline" onClick={() => setDialog("assign")}>{t("people.assign")}</button>
        <button type="button" className="text-accent hover:underline" onClick={() => setDialog("agree")}>{t("people.agree")}</button>
      </div>
      {dialog === "assign" && <AssignDialog id={d.id} names={named.map((p) => p.name)} free={free} onClose={() => setDialog(null)} />}
      {dialog === "agree" && <AgreementDialog d={d} files={files} onClose={() => setDialog(null)} />}
    </Card>
  );
}

function AssignDialog({ id, names, free, onClose }: { id: number; names: string[]; free: number; onClose: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [text, setText] = useState(names.join(", "));
  const [q, setQ] = useState("");
  const [which, setWhich] = useState<"free" | "open" | "all">(free ? "free" : "open");
  const people = nameList(text);
  const run = useMutation({
    mutationFn: (to: string[]) => ann.assign(id, { names: to, q: q || undefined, status: which === "all" ? undefined : "unlabeled,in_progress", only_free: which === "free" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["ann"] }),
  });
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose(); }} title={t("people.assign_title")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(people); }}>
        <p className="m-0 text-[13px] text-muted">{t("people.assign_explain")}</p>
        <Field label={t("people.names")} htmlFor="pa-names" hint={t("people.names_hint")}>
          <input id="pa-names" value={text} onChange={(e) => { setText(e.target.value); run.reset(); }} placeholder={t("people.names_placeholder")} className={inputCls} />
        </Field>
        <Field label={t("people.which")} htmlFor="pa-which">
          <select id="pa-which" value={which} onChange={(e) => { setWhich(e.target.value as typeof which); run.reset(); }} className={inputCls}>
            {(["free", "open", "all"] as const).map((k) => <option key={k} value={k}>{t(`people.which_${k}`)}</option>)}
          </select>
        </Field>
        <Field label={t("split.name")} htmlFor="pa-q"><input id="pa-q" value={q} onChange={(e) => { setQ(e.target.value); run.reset(); }} placeholder="cam3" className={inputCls} /></Field>
        {run.data && <p role="status" className="m-0 text-sm text-accent">{Object.entries(run.data.assigned).map(([k, n]) => t("people.got", { name: k || t("people.nobody"), n })).join(" · ")}</p>}
        {run.error && <ErrorBox error={run.error} />}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="ghost" disabled={run.isPending || which === "free"} onClick={() => run.mutate([""])}>{t("people.take_back")}</Button>
          <Button type="submit" variant="primary" disabled={run.isPending || !people.length}>{t(people.length > 1 ? "people.share_out" : "people.give")}</Button>
        </div>
      </form>
    </Modal>
  );
}

const pct = (v: number | null | undefined) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);

function AgreementDialog({ d, files, onClose }: { d: DatasetInfo; files: number; onClose: () => void }) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const projects = useQuery({ queryKey: ["ann", "projects"], queryFn: ann.projects, staleTime: 0 });
  const others = (projects.data?.find((p) => p.id === d.project_id)?.datasets ?? []).filter((x) => x.id !== d.id);
  const [picked, setPicked] = useState<number | null>(null);
  const other = picked ?? others[others.length - 1]?.id ?? null;
  const rep = useQuery({ queryKey: ["ann", "agreement", d.id, other], queryFn: () => ann.agreement(d.id, other!), enabled: other != null, staleTime: 0 });
  const [who, setWho] = useState("");
  const [share, setShare] = useState(0.1);
  const make = useMutation({
    mutationFn: () => ann.second(d.id, { share, assignee: who }),
    onSuccess: (x) => { setPicked(x.id); void qc.invalidateQueries({ queryKey: ["ann"] }); },
  });
  const n = Math.max(1, Math.round(files * share));
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose(); }} title={t("people.agree_title")} wide>
      <div className="flex flex-col gap-5">
        <p className="m-0 text-[13px] text-muted">{t("people.agree_explain")}</p>
        <form className="grid items-end gap-4 sm:grid-cols-[1fr_1fr_auto]" onSubmit={(e) => { e.preventDefault(); make.mutate(); }}>
          <Field label={t("people.second_who")} htmlFor="pg-who"><input id="pg-who" value={who} maxLength={60} onChange={(e) => setWho(e.target.value)} className={inputCls} /></Field>
          <Field label={t("people.second_share", { p: Math.round(share * 100), n })} htmlFor="pg-share"><input id="pg-share" type="range" min={0.05} max={1} step={0.05} value={share} onChange={(e) => setShare(Number(e.target.value))} /></Field>
          <Button type="submit" disabled={make.isPending || !files}>{t("people.second_make")}</Button>
        </form>
        {make.data && <p role="status" className="m-0 text-sm text-accent">{t("people.second_made", { name: make.data.name })} <Link to={`/data/${make.data.id}`} onClick={onClose}>{t("people.open")}</Link></p>}
        {make.error && <ErrorBox error={make.error} />}
        {others.length > 0 && (
          <Field label={t("people.compare_with")} htmlFor="pg-other">
            <select id="pg-other" value={other ?? ""} onChange={(e) => setPicked(Number(e.target.value))} className={inputCls}>
              {others.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
            </select>
          </Field>
        )}
        {rep.error ? <ErrorBox error={rep.error} /> : rep.isLoading && other != null ? <Loading /> : rep.data ? <AgreementReport rep={rep.data} /> : null}
      </div>
    </Modal>
  );
}

/** The numbers of a comparison, what was mixed up, and the files to talk about. */
export function AgreementReport({ rep }: { rep: Agreement }) {
  const { t } = useTranslation();
  const name = (v: string) => (v === "-" ? t("people.nothing") : v);
  const { classes: c, shapes: s, pixels: p } = rep;
  const facts: [string, string][] = [
    ...(c ? [["same_class", pct(c.same)], ["kappa", c.kappa == null ? "–" : c.kappa.toFixed(2)]] as [string, string][] : []),
    ...(p ? [["same_pixels", pct(p.same)], ["kappa", p.kappa == null ? "–" : p.kappa.toFixed(2)], ["miou", pct(p.miou)]] as [string, string][] : []),
    ...(s ? [["f1", pct(s.f1)], ["overlap", pct(s.overlap)], ["counts", `${s.first} / ${s.second}`]] as [string, string][] : []),
    ...(s?.texts != null ? [["texts", pct(s.texts)]] as [string, string][] : []),
    ...(s?.points != null ? [["points", pct(s.points)]] as [string, string][] : []),
  ];
  const differ = rep.files.filter((f) => f.differs), open = differ.filter((f) => !f.settled).length;
  return (
    <section data-testid="agreement" className="flex flex-col gap-4">
      <p className="m-0 text-sm">
        {t("people.compared", { n: rep.items })}
        {rep.waiting > 0 && ` ${t("people.waiting", { n: rep.waiting })}`}
        {rep.unshared > 0 && ` ${t("people.unshared", { n: rep.unshared })}`}
      </p>
      {facts.length > 0 && (
        <dl className="m-0 grid grid-cols-2 gap-3 sm:grid-cols-3">
          {facts.map(([k, v], i) => (
            <div key={i} className="rounded-lg border border-line p-3" title={t(`people.${k}_hint`)}>
              <dt className="text-xs text-muted">{t(`people.${k}`)}</dt><dd className="m-0 text-lg">{v}</dd>
            </div>
          ))}
        </dl>
      )}
      {(c?.kappa != null || p?.kappa != null) && <p className="m-0 text-xs text-muted">{t("people.kappa_hint")}</p>}
      {rep.pairs.length > 0 && (
        <div>
          <h4 className="m-0 mb-1 text-sm">{t("people.differences")}</h4>
          <table className="w-full text-sm">
            <thead><tr className="text-left text-xs text-muted"><th className="font-normal">{rep.first.name}</th><th className="font-normal">{rep.second.name}</th><th className="text-right font-normal">{t(p ? "people.pixels" : "people.times")}</th></tr></thead>
            <tbody>{rep.pairs.slice(0, 8).map((x, i) => <tr key={i}><td>{name(x.first)}</td><td>{name(x.second)}</td><td className="text-right font-mono">{x.count.toLocaleString()}</td></tr>)}</tbody>
          </table>
        </div>
      )}
      {differ.length > 0 ? (
        <div>
          <div className="mb-1 flex items-center gap-3">
            <h4 className="m-0 text-sm">{t("people.files", { n: differ.length })}</h4>
            <Link to={`/data/${rep.first.id}/settle/${rep.second.id}`} className="ml-auto text-sm">{t(open ? "settle.start" : "settle.look", { n: open })}</Link>
          </div>
          <ul className="m-0 max-h-56 list-none overflow-y-auto p-0 text-sm">
            {differ.slice(0, 100).map((f) => (
              <li key={f.first} className="flex items-center gap-3 py-0.5">
                <span className="w-14 text-right font-mono text-muted">{f.score < 1 ? pct(f.score) : ""}</span>
                <span className="min-w-0 flex-1 truncate" title={f.name}>{f.name}</span>{f.settled && <span className="text-xs text-accent">{t("settle.done")}</span>}
                <Link to={openCompared(rep, f, "first")}>{f.by[0] || rep.first.name}</Link>
                <Link to={openCompared(rep, f, "second")}>{f.by[1] || rep.second.name}</Link>
              </li>
            ))}
          </ul>
        </div>
      ) : rep.items > 0 && <p className="m-0 text-sm text-accent">{t("people.all_same")}</p>}
    </section>
  );
}
