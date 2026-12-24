// What `analyze explore` found in the data and what `analyze profile` measured of a training.
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import clsx from "clsx";

import { thumbAt, type Explored, type Profiled } from "../lib/analysis";
import { api } from "../lib/api";
import { fmtBytes } from "../lib/format";
import { Button, Card, Tag, compactCls } from "./ui";

const cell = "border-b border-line px-2.5 py-2";
const head = `${cell} text-left text-xs font-medium text-muted`;
const PAGE = 24;

// ------------------------------------------------------------------ the data
export function ExploreView({ jobId, data }: { jobId: number; data: Explored }) {
  const { t } = useTranslation();
  const [at, setAt] = useState<number | null>(null);
  const [across, setAcross] = useState(false);
  const [more, setMore] = useState(PAGE);
  const [find, setFind] = useState("");
  const groups = across ? data.groups.filter((g) => g.splits.length > 1) : data.groups;
  const copies = data.groups.reduce((n, g) => n + g.items.length - 1, 0);
  // every pair once: how much of the later part (validation) is in the earlier one (training)
  const pool = (s: string) => data.splits.some((x) => x.name === s && x.pool);
  const pairs = data.splits.flatMap((a, i) => data.splits.slice(i + 1).map((b) => (a.pool ? [a, b] : [b, a]))).map(([a, b]) => ({ a: a.name, b: b.name, n: data.leaked[a.name]?.[b.name] ?? 0 })).filter((x) => x.n);
  const leaks = pairs.filter((x) => !pool(x.a)), known = pairs.filter((x) => pool(x.a));
  const split = (s: string) => t(`ex.split_${s}`, { defaultValue: s });
  const hits = useMemo(() => {
    const q = find.trim().toLowerCase();
    return q ? data.items.map((it, i) => ({ it, i })).filter(({ it }) => it.key.toLowerCase().includes(q) || it.text.toLowerCase().includes(q)).slice(0, PAGE).map(({ i }) => i) : [];
  }, [find, data]);

  const thumb = (i: number, note?: string) => {
    const it = data.items[i];
    const s = data.sheets, place = s && thumbAt(s, i);
    return (
      <button key={i} type="button" onClick={() => setAt(i)} aria-pressed={at === i} title={it.key}
        className={clsx("flex w-[136px] flex-col gap-1 rounded-lg border p-1 text-left text-xs", at === i ? "border-accent bg-accent-soft" : "border-transparent hover:bg-hover")}>
        {place && <span role="img" aria-label={it.key} className="block rounded bg-inner bg-no-repeat" style={{ width: s.size, height: s.size, backgroundImage: `url("${api.fileUrl(jobId, place.file)}")`, backgroundPosition: `-${place.x}px -${place.y}px` }} />}
        <span className="block truncate font-mono text-[11px]" dir="rtl"><bdi>{it.key}</bdi></span>
        <span className="block truncate text-muted">{split(it.split)}{it.text && ` · ${it.text}`}</span>
        {note && <span className="num block text-muted">{note}</span>}
      </button>
    );
  };
  const grid = (list: number[], note?: (k: number) => string | undefined) => <div className="flex flex-wrap gap-2">{list.map((i, k) => thumb(i, note?.(k)))}</div>;
  const picked = at == null ? null : data.items[at];

  return (
    <>
      <Card title={t("ex.title")} extra={<input value={find} onChange={(e) => setFind(e.target.value)} placeholder={t("ex.find")} aria-label={t("ex.find")} className={`${compactCls} w-52`} />}>
        <p className="m-0 text-sm">{data.splits.map((s) => `${split(s.name)} ${s.count}`).join(" · ")}<span className="text-muted"> · {t("ex.features", { name: data.features.node ? `${data.features.name} (${data.features.node})` : t(`ex.f_${data.features.name}`, { defaultValue: data.features.name }) })}</span></p>
        {leaks.length > 0 && (
          <ul role="alert" className="mt-3 mb-0 list-none rounded-lg border border-red p-3 text-sm">
            {leaks.map(({ a, b, n }) => <li key={`${a}/${b}`}>⚠ {t("ex.leaked", { n, a: split(a), b: split(b) })}</li>)}
          </ul>)}
        {known.map(({ a, b, n }) => <p key={`${a}/${b}`} className="mb-0 mt-2 text-sm">{t("ex.known", { n, b: split(b) })}</p>)}
        {data.notes.map((n) => <p key={n} className="mb-0 mt-2 text-xs text-gold">{n}</p>)}
        <p className="mb-0 mt-2 text-xs text-muted">{t("ex.only_a_list")}</p>
        {find.trim() && <div className="mt-3">{hits.length ? grid(hits) : <p className="m-0 text-sm text-muted">{t("ex.not_found")}</p>}</div>}
      </Card>

      {picked && at != null && (
        <Card title={t("ex.like", { name: picked.key })} extra={<>{picked.item != null && <Link to={`/annotate/${picked.item}`}>{t("ex.annotate")}</Link>}<button type="button" className="text-accent hover:underline" onClick={() => setAt(null)}>{t("common.close")}</button></>}>
          {picked.path && <p className="mt-0 mb-3 break-all font-mono text-xs text-muted">{picked.path}</p>}
          <div data-testid="neighbours">{grid(data.neighbours[at], (k) => t("ex.nearness", { v: data.nearness[at][k].toFixed(2) }))}</div>
        </Card>)}
      {data.like && (
        <Card title={t("ex.like", { name: data.like.path.split(/[\\/]/).pop() })}>{grid(data.like.items.map((r) => r.item), (k) => t("ex.nearness", { v: data.like!.items[k].nearness.toFixed(2) }))}</Card>)}

      <Card title={t("ex.copies", { n: copies })} extra={data.groups.length > 0 && <>
        {data.splits.length > 1 && <label className="flex items-center gap-1.5"><input type="checkbox" className="h-4 w-4 accent-[var(--accent)]" checked={across} onChange={(e) => setAcross(e.target.checked)} />{t("ex.across")}</label>}
        <a href={api.fileUrl(jobId, "duplicates.csv")} download>{t("ex.csv")}</a></>}>
        {data.groups.length === 0 ? <p className="m-0 text-sm text-muted">{t("ex.no_copies")}</p> : (
          <ul className="m-0 flex list-none flex-col gap-3 p-0" data-testid="copies">
            {groups.slice(0, more).map((g) => (
              <li key={g.items[0]} className="border-t border-line pt-3 first:border-0 first:pt-0">
                <div className="mb-1 flex flex-wrap items-center gap-2 text-xs text-muted">{t("ex.group", { n: g.items.length, v: g.nearness.toFixed(3) })}{g.splits.length > 1 && <Tag tone={g.splits.filter((x) => !pool(x)).length > 1 ? "red" : "muted"}>{g.splits.map(split).join(" + ")}</Tag>}{g.texts_differ && <Tag tone="gold">{t("ex.differ")}</Tag>}</div>
                {grid(g.items.slice(0, 12))}
                {g.items.length > 12 && <p className="mb-0 mt-1 text-xs text-muted">{t("ex.and_more", { n: g.items.length - 12 })}</p>}
              </li>
            ))}
          </ul>)}
        {groups.length > more && <Button className="mt-3" onClick={() => setMore(more + PAGE)}>{t("ex.show_more", { n: groups.length - more })}</Button>}
      </Card>

      {data.outliers.length > 0 && (
        <Card title={t("ex.outliers")}><p className="mt-0 mb-3 text-sm text-muted">{t("ex.outliers_what")}</p>{grid(data.outliers.map((o) => o.item))}</Card>)}
      {data.blank.length > 0 && <Card title={t("ex.blank", { n: data.blank.length })}>{grid(data.blank.slice(0, PAGE))}{data.blank.length > PAGE && <p className="mb-0 mt-1 text-xs text-muted">{t("ex.and_more", { n: data.blank.length - PAGE })}</p>}</Card>}
      {data.suggested.length > 0 && (
        <Card title={t("ex.suggested")} extra={<a href={api.fileUrl(jobId, "suggested.txt")} download>{t("ex.list")}</a>}>
          <p className="mt-0 mb-3 text-sm text-muted">{t("ex.suggested_what")}</p>
          {grid(data.suggested.map((s) => s.item), (k) => `${k + 1}`)}
        </Card>)}
    </>
  );
}

// ------------------------------------------------------------------ the training
export const ms = (s: number) => (s >= 1 ? `${s.toFixed(2)} s` : `${(s * 1000).toFixed(s >= 0.01 ? 0 : 2)} ms`);

/** Rows of a name, a bar and its value: magnitudes of one kind, so all bars have one colour. */
function Bars({ rows, max, testid }: { rows: { key: string; name: string; hint?: string; value: number; text: string; strong?: boolean }[]; max: number; testid?: string }) {
  return (
    <ul className="m-0 flex list-none flex-col gap-0.5 p-0 text-sm" data-testid={testid}>
      {rows.map((r) => (
        <li key={r.key} title={r.hint ?? `${r.name}: ${r.text}`} className="grid grid-cols-[minmax(90px,180px)_1fr_minmax(110px,auto)] items-center gap-3 rounded px-1 py-1 hover:bg-hover">
          <span className={clsx("truncate", r.strong && "font-bold")}>{r.name}</span>
          <span aria-hidden="true" className="h-3"><span className="block h-3 rounded-r" style={{ width: `${max ? Math.max((r.value / max) * 100, 0.4) : 0}%`, background: "var(--accent)" }} /></span>
          <span className={clsx("num text-right", r.strong && "font-bold")}>{r.text}</span>
        </li>
      ))}
    </ul>
  );
}

export function ProfileView({ data }: { data: Profiled }) {
  const { t } = useTranslation();
  const slowest = Math.max(...data.stages.map((s) => s.seconds));
  const memory = data.memory.parts.reduce((n, p) => n + p.bytes, 0);
  const parts = [...data.parts].sort((a, b) => b.seconds - a.seconds);
  const [all, setAll] = useState(false);
  const cost = data.data.read + data.data.prepare;
  return (
    <>
      <Card title={t("pf.title")}>
        <p className="m-0 text-lg font-bold" data-testid="bottleneck">{t("pf.bottleneck", { name: t(`pf.s_${data.bottleneck}`), p: Math.round((data.stages.find((s) => s.name === data.bottleneck)?.share ?? 0) * 100) })}</p>
        <p className="mt-1 mb-4 text-sm">{t(`pf.a_${data.bottleneck}`)}</p>
        <Bars testid="stages" max={slowest} rows={data.stages.map((s) => ({ key: s.name, name: t(`pf.s_${s.name}`), value: s.seconds, text: `${ms(s.seconds)} · ${(s.share * 100).toFixed(1)}%`, strong: s.name === data.bottleneck }))} />
        <p className="mb-0 mt-3 text-xs text-muted">{t("pf.per_step", { step: ms(data.step_seconds), rate: data.samples_per_second.toFixed(1), device: data.device, batch: data.accumulate > 1 ? `${data.batch} × ${data.accumulate}` : data.batch, workers: data.workers, amp: data.amp, steps: data.steps })}</p>
        {data.device === "cpu" && <p className="mb-0 mt-1 text-xs text-gold">{t("pf.on_cpu")}</p>}
      </Card>
      {data.data.samples > 0 && (
        <Card title={t("pf.data")}>
          <p className="m-0 text-sm">{t("pf.data_cost", { read: ms(data.data.read), prepare: ms(data.data.prepare) })} {cost > 0 && t("pf.workers", { n: data.workers_needed, have: data.workers })}</p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full border-collapse text-sm">
              <thead><tr><th scope="col" className={head}>{t("pf.function")}</th><th scope="col" className={head}>{t("pf.where")}</th><th scope="col" className={`${head} text-right`}>{t("pf.per_sample")}</th><th scope="col" className={`${head} text-right`}>{t("pf.calls")}</th></tr></thead>
              <tbody>{data.data.slow.map((s, i) => <tr key={i}><td className={`${cell} font-mono`}>{s.name}</td><td className={`${cell} font-mono text-xs text-muted`}>{s.where}</td><td className={`${cell} num text-right`}>{ms(s.seconds)}</td><td className={`${cell} num text-right`}>{s.calls}</td></tr>)}</tbody>
            </table>
          </div>
        </Card>)}
      <Card title={t("pf.memory")}>
        <Bars testid="memory" max={Math.max(...data.memory.parts.map((p) => p.bytes))} rows={data.memory.parts.map((p) => ({ key: p.name, name: t(`pf.m_${p.name}`), value: p.bytes, text: `${fmtBytes(p.bytes)} · ${Math.round((p.bytes / memory) * 100)}%` }))} />
        <p className="mb-0 mt-3 text-xs text-muted">{data.memory.peak ? t("pf.peak", { peak: fmtBytes(data.memory.peak), total: fmtBytes(data.memory.total) }) : t("pf.no_peak")} {t("pf.checkpoint", { size: fmtBytes(data.checkpoint.bytes), time: ms(data.checkpoint.seconds) })}</p>
      </Card>
      {parts.length > 0 && (
        <Card title={t("pf.parts")}>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-sm" data-testid="parts">
              <thead><tr><th scope="col" className={head}>{t("pf.part")}</th><th scope="col" className={head}>{t("pf.type")}</th><th scope="col" className={`${head} text-right`}>{t("pf.s_forward")}</th><th scope="col" className={`${head} text-right`}>{t("pf.kept")}</th><th scope="col" className={`${head} text-right`}>{t("pf.parameters")}</th></tr></thead>
              <tbody>{(all ? parts : parts.slice(0, 12)).map((p) => <tr key={p.name}><td className={`${cell} font-mono`}>{p.name}</td><td className={`${cell} text-muted`}>{p.type}</td><td className={`${cell} num text-right`}>{ms(p.seconds)}</td><td className={`${cell} num text-right`}>{fmtBytes(p.kept)}</td><td className={`${cell} num text-right`}>{p.parameters.toLocaleString()}</td></tr>)}</tbody>
            </table>
          </div>
          {parts.length > 12 && !all && <Button className="mt-3" onClick={() => setAll(true)}>{t("ex.show_more", { n: parts.length - 12 })}</Button>}
          <p className="mb-0 mt-2 text-xs text-muted">{t("pf.kept_what")}</p>
        </Card>)}
    </>
  );
}
