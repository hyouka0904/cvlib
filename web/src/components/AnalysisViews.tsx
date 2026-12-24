import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState, type MouseEvent, type PointerEvent as RPointerEvent, type SVGProps } from "react";
import { useTranslation } from "react-i18next";
import clsx from "clsx";

import {
  analysisApi, cropOf, curve, frequentClasses, thumbAt, MAX_COLOURS,
  type Explored, type Features, type FigureFormat, type FigureOptions, type Pictures, type Point, type Profiled, type Robustness,
} from "../lib/analysis";
import { ACTIVE, api, type Job } from "../lib/api";
import { useTheme } from "../lib/theme";
import { LineChartView } from "./Chart";
import { ExploreView, ProfileView } from "./DataViews";
import { Modal } from "./Modal";
import { fmtMetric } from "./TaskReport";
import { Button, Card, ErrorBox, Field, compactCls, inputCls } from "./ui";

const cell = "border-b border-line px-2.5 py-2";
const head = `${cell} text-left text-xs font-medium text-muted`;
const check = "h-4 w-4 accent-[var(--accent)]";
const corruptionKey = (name: string) => `an.c_${name.replace(/\./g, "_")}`;

// ------------------------------------------------------------------ robustness
export function RobustView({ data }: { data: Robustness }) {
  const { t } = useTranslation();
  const [what, setWhat] = useState("all");
  const rows = data.models[0]?.results ?? [];
  const groups = [...new Set(rows.map((r) => r.group))];
  const label = (n: string) => (n === "all" ? t("an.all_average") : groups.includes(n) ? t(`an.group_${n}`) : t(corruptionKey(n), { defaultValue: n }));
  const series = useMemo(() => data.models.map((m) => ({ name: m.name, data: curve(m, data.strengths, what) })), [data, what]);
  const metric = [...new Set(data.models.map((m) => `${m.metric}${m.percent ? " (%)" : ""} ${m.better === "lower" ? "↓" : "↑"}`))].join(" · ");
  return (
    <>
      <Card title={t("an.robust")} extra={
        <select aria-label={t("an.shown")} className={compactCls} value={what} onChange={(e) => setWhat(e.target.value)}>
          <option value="all">{label("all")}</option>
          <optgroup label={t("an.groups")}>{groups.map((g) => <option key={g} value={g}>{label(g)}</option>)}</optgroup>
          <optgroup label={t("an.single")}>{rows.map((r) => <option key={r.name} value={r.name}>{label(r.name)}</option>)}</optgroup>
        </select>}>
        {data.done < data.total && <p className="mt-0 text-sm text-muted">{t("an.progress", { done: data.done, total: data.total })}</p>}
        <LineChartView series={series} height={320} />
        <p className="mb-0 mt-2 text-xs text-muted">{t("an.robust_axes", { metric, what: label(what) })}{data.limit ? ` ${t("an.robust_limit", { n: data.limit })}` : ""}</p>
      </Card>
      <Card title={t("an.robust_table")}>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm" data-testid="robust-table">
            <thead><tr>
              <th scope="col" className={head}>{t("overview.model")}</th><th scope="col" className={head}>{t("an.disturbance")}</th>
              <th scope="col" className={head}>{t("an.clean")}</th>
              {data.strengths.map((s) => <th key={s} scope="col" className={head}>{t("an.strength_n", { n: s })}</th>)}
              <th scope="col" className={head}>{t("an.mean")}</th><th scope="col" className={head}>{t("an.kept")}</th>
            </tr></thead>
            <tbody>
              {data.models.flatMap((m) => m.results.map((r) => (
                <tr key={`${m.name}/${r.name}`}>
                  <th scope="row" className={`${cell} text-left font-medium`}>{m.name}</th>
                  <td className={cell}>{label(r.name)}</td>
                  <td className={`${cell} num`}>{fmtMetric(m.clean, m.percent)}</td>
                  {r.values.map((v, i) => <td key={i} className={`${cell} num`}>{fmtMetric(v, m.percent)}</td>)}
                  <td className={`${cell} num font-bold`}>{fmtMetric(r.mean, m.percent)}</td>
                  <td className={`${cell} num`}>{r.kept == null ? "—" : `${(r.kept * 100).toFixed(0)}%`}</td>
                </tr>
              )))}
            </tbody>
          </table>
        </div>
        <p className="mb-0 mt-2 text-xs text-muted">{t("an.kept_hint")}</p>
      </Card>
    </>
  );
}

// ------------------------------------------------------------------ features
// Three hues that everyone can tell apart in any arrangement, on both themes; each also has a shape of its own.
const DOTS = { dark: ["#338ced", "#e76624", "#00a888"], light: ["#257de0", "#f47230", "#00b894"] };

function Dot({ slot, x, y, r, ...p }: { slot: number; x: number; y: number; r: number } & Omit<SVGProps<SVGPathElement>, "x" | "y" | "r" | "slot">) {
  const d = slot === 1 ? `M${x - r} ${y - r}h${2 * r}v${2 * r}h${-2 * r}z` : slot === 2 ? `M${x} ${y - r * 1.25}l${r * 1.2} ${r * 2.1}h${-r * 2.4}z` : `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
  return <path d={d} {...p} />;
}

const BOX = 420;

export function FeaturesView({ jobId, data }: { jobId: number; data: Features }) {
  const { t } = useTranslation();
  const theme = useTheme((s) => s.theme);
  const [way, setWay] = useState<"tsne" | "pca">("tsne");
  const [shown, setShown] = useState<number[]>(() => frequentClasses(data.labels));
  const [at, setAt] = useState<number | null>(null);
  const [kept, setKept] = useState<number | null>(null); // clicked: stays while the pointer moves on
  const classes = useMemo(() => [...new Set(data.labels.filter((l): l is number => l != null))].sort((a, b) => a - b), [data]);
  const name = (l: number | null) => (l == null ? t("an.no_class") : data.classes[l] ?? String(l));
  const i = at ?? kept;
  const thumb = i != null && data.sheets ? thumbAt(data.sheets, i) : null;
  // the coloured dots last, so the grey ones never hide them
  const order = useMemo(() => data.keys.map((_, k) => k).sort((a, b) => Number(shown.includes(data.labels[a] ?? -1)) - Number(shown.includes(data.labels[b] ?? -1))), [data, shown]);
  const pick = (slot: number, value: string) => setShown((s) => { const n = [...s]; if (value === "") n.splice(slot, 1); else n[slot] = Number(value); return [...new Set(n)]; });
  return (
    <Card title={t("an.features")} extra={
      <select aria-label={t("an.projection")} className={compactCls} value={way} onChange={(e) => setWay(e.target.value as "tsne" | "pca")}><option value="tsne">t-SNE</option><option value="pca">PCA</option></select>}>
      <p className="mt-0 mb-3 text-sm text-muted">{t(way === "tsne" ? "an.tsne_note" : "an.pca_note")}</p>
      {classes.length > 0 && (
        <div role="group" aria-label={t("an.coloured")} className="mb-3 flex flex-wrap items-center gap-3 text-sm">
          <span className="text-muted">{t("an.coloured")}</span>
          {Array.from({ length: Math.min(MAX_COLOURS, classes.length, shown.length + 1) }, (_, slot) => (
            <span key={slot} className="flex items-center gap-1.5">
              <svg width={14} height={14} aria-hidden="true"><Dot slot={slot} x={7} y={7} r={5} fill={slot < shown.length ? DOTS[theme][slot] : "var(--muted)"} /></svg>
              <select aria-label={t("an.class_n", { n: slot + 1 })} className={compactCls} value={shown[slot] ?? ""} onChange={(e) => pick(slot, e.target.value)}>
                <option value="">{t("an.nothing")}</option>
                {classes.filter((c) => c === shown[slot] || !shown.includes(c)).map((c) => <option key={c} value={c}>{name(c)}</option>)}
              </select>
            </span>
          ))}
          {classes.length > shown.length && <span className="flex items-center gap-1.5 text-muted"><svg width={14} height={14} aria-hidden="true"><circle cx={7} cy={7} r={4} fill="var(--muted)" opacity={0.6} /></svg>{t("an.other_classes")}</span>}
        </div>)}
      <div className="grid gap-5 xl:grid-cols-[1fr_260px]">
        <div className="grid gap-5 md:grid-cols-2">
          {data.models.map((m) => {
            const pts = m[way];
            const lo = [0, 1].map((a) => Math.min(...pts.map((p) => p[a])));
            const span = Math.max(...[0, 1].map((a) => Math.max(...pts.map((p) => p[a])) - lo[a])) || 1; // one scale for both directions
            const mid = [0, 1].map((a) => (Math.max(...pts.map((p) => p[a])) + lo[a]) / 2);
            const pos = (p: Point) => [0, 1].map((a) => BOX / 2 + ((a ? -1 : 1) * (p[a] - mid[a]) * (BOX - 28)) / span);
            const nearest = (e: MouseEvent<SVGSVGElement>) => {
              const b = e.currentTarget.getBoundingClientRect();
              const q = [((e.clientX - b.left) / b.width) * BOX, ((e.clientY - b.top) / b.height) * BOX];
              let best: number | null = null, near = 14 ** 2;
              pts.forEach((p, k) => { const [x, y] = pos(p); const d = (x - q[0]) ** 2 + (y - q[1]) ** 2; if (d <= near) { near = d; best = k; } });
              return best;
            };
            return (
              <figure key={m.name} className="m-0 min-w-0">
                <figcaption className="mb-1 text-sm"><b>{m.name}</b> <span className="text-xs text-muted">{m.node} · {t("an.dims", { n: m.dims })}{way === "pca" && ` · ${t("an.explained", { p: Math.round(m.explained.reduce((a, b) => a + b, 0) * 100) })}`}</span></figcaption>
                <svg viewBox={`0 0 ${BOX} ${BOX}`} role="img" aria-label={`${m.name}: ${way === "tsne" ? "t-SNE" : "PCA"}`} className="block w-full rounded-xl border border-line bg-inner" data-testid="feature-map"
                  onPointerLeave={() => setAt(null)}
                  onPointerMove={(e) => setAt(nearest(e))}
                  onClick={(e) => setKept(nearest(e))}>
                  {order.map((k) => {
                    const slot = shown.indexOf(data.labels[k] ?? -1);
                    const [x, y] = pos(pts[k]);
                    return <Dot key={k} slot={slot} x={x} y={y} r={slot < 0 ? 3 : 4} fill={slot < 0 ? "var(--muted)" : DOTS[theme][slot]} opacity={slot < 0 ? 0.6 : 1} stroke="var(--inner)" strokeWidth={slot < 0 ? 0 : 1} />;
                  })}
                  {i != null && pts[i] && <circle cx={pos(pts[i])[0]} cy={pos(pts[i])[1]} r={8} fill="none" stroke="var(--text)" strokeWidth={2} />}
                </svg>
                {m.neighbours != null && <p className="mb-0 mt-1 text-xs text-muted">{t("an.neighbours", { p: (m.neighbours * 100).toFixed(1) })}</p>}
              </figure>
            );
          })}
        </div>
        <aside aria-label={t("an.sample")} aria-live="polite" className="self-start rounded-xl border border-line p-3 text-sm xl:sticky xl:top-4">
          {i == null ? <p className="m-0 text-muted">{t("an.point_at")}</p> : (
            <>
              {thumb && data.sheets && (
                <div role="img" aria-label={data.keys[i]} data-testid="feature-thumb" className="mb-2 rounded-lg" style={{ width: data.sheets.size, height: data.sheets.size, backgroundImage: `url("${api.fileUrl(jobId, thumb.file)}")`, backgroundPosition: `-${thumb.x}px -${thumb.y}px` }} />)}
              <div className="break-all font-mono text-xs">{data.keys[i]}</div>
              {classes.length > 0 && <div className="mt-1">{t("an.class")}: <b>{name(data.labels[i])}</b></div>}
              {data.models.map((m) => m.scores?.[i] != null && <div key={m.name} className="mt-1 text-muted">{m.name}: <span className="num text-text">{m.scores[i]!.toFixed(3)}</span> {m.scored_by}</div>)}
            </>)}
        </aside>
      </div>
    </Card>
  );
}

// ------------------------------------------------------------------ pictures and figures
/** One picture on which an area can be drawn. */
function CropPicker({ src, value, onChange }: { src: string; value: number[] | null; onChange: (c: number[] | null) => void }) {
  const { t } = useTranslation();
  const [from, setFrom] = useState<Point | null>(null);
  const [to, setTo] = useState<Point | null>(null);
  const at = (e: RPointerEvent<HTMLDivElement>): Point => { const b = e.currentTarget.getBoundingClientRect(); return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height]; };
  const c = from && to ? cropOf(from, to) : value;
  return (
    <div className="flex flex-wrap items-start gap-4">
      <div data-testid="crop" className="relative max-w-full cursor-crosshair touch-none select-none" onPointerDown={(e) => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId); setFrom(at(e)); setTo(null); }}
        onPointerMove={(e) => from && setTo(at(e))} onPointerCancel={() => { setFrom(null); setTo(null); }}
        onPointerUp={(e) => { if (from) onChange(cropOf(from, at(e))); setFrom(null); setTo(null); }}>
        <img src={src} alt={t("an.crop")} draggable={false} className="block max-h-64 max-w-full rounded-lg" />
        {c && <span className="absolute border-2 border-accent bg-accent/15" style={{ left: `${c[0] * 100}%`, top: `${c[1] * 100}%`, width: `${c[2] * 100}%`, height: `${c[3] * 100}%` }} />}
      </div>
      <div className="flex max-w-64 flex-col gap-2 text-sm">
        <span className="text-muted">{t("an.crop_hint")}</span>
        <div className="grid grid-cols-2 gap-2">
          {["x", "y", "w", "h"].map((k, i) => (
            <label key={k} className="flex items-center gap-1.5 text-xs text-muted">{t(`an.crop_${k}`)}
              <input type="number" min={0} max={100} step={1} className={`${compactCls} w-20`} value={Math.round((value ?? [0, 0, 1, 1])[i] * 100)}
                onChange={(e) => {
                  const v = [...(value ?? [0, 0, 1, 1])];
                  v[i] = Math.min(1, Math.max(i > 1 ? 0.02 : 0, Number(e.target.value) / 100));
                  if (i < 2) v[i + 2] = Math.min(v[i + 2], 1 - v[i]); else v[i] = Math.min(v[i], 1 - v[i - 2]);
                  onChange(v[2] >= 0.02 && v[3] >= 0.02 ? v : null);
                }} /></label>
          ))}
        </div>
        <Button onClick={() => onChange(null)} disabled={!value}>{t("an.crop_none")}</Button>
      </div>
    </div>
  );
}

function FigureDialog({ jobId, data, rows, onClose }: { jobId: number; data: Pictures; rows: string[]; onClose: () => void }) {
  const { t } = useTranslation();
  const chosen = data.rows.filter((r) => rows.includes(r.key));
  const hasInput = chosen.some((r) => r.input?.image), hasTruth = chosen.some((r) => r.truth?.image);
  const [columns, setColumns] = useState(data.models.map((_, i) => i));
  const [labels, setLabels] = useState<Record<string, string>>({});
  const [flags, setFlags] = useState({ show_input: hasInput, show_truth: hasTruth, values: true, names: false });
  const [width, setWidth] = useState("175");
  const [dpi, setDpi] = useState("300");
  const [crops, setCrops] = useState<Record<string, number[]>>({});
  const [row, setRow] = useState(rows[0]);
  const base = chosen.find((r) => r.key === row);
  const picture = [base?.input, base?.truth, ...(base?.models ?? [])].find((p) => p?.image)?.image;
  const options = useMemo((): FigureOptions => ({ rows, columns, labels: Object.fromEntries(Object.entries(labels).filter(([, v]) => v.trim())), ...flags, crops, width: Number(width) / 25.4, dpi: Number(dpi) }), [rows, columns, labels, flags, crops, width, dpi]);
  const [asked, setAsked] = useState(options);
  useEffect(() => { const h = setTimeout(() => setAsked(options), 400); return () => clearTimeout(h); }, [options]);
  const preview = useQuery({ queryKey: ["figure", jobId, asked], queryFn: () => analysisApi.figure(jobId, "png", { ...asked, dpi: 110 }), retry: false, placeholderData: (old) => old });
  const url = useMemo(() => (preview.data ? URL.createObjectURL(preview.data.file) : null), [preview.data]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  const save = useMutation({
    mutationFn: async (format: FigureFormat) => {
      const { file } = await analysisApi.figure(jobId, format, options);
      const href = URL.createObjectURL(file);
      const a = document.createElement("a");
      a.href = href;
      a.download = `figure-${jobId}.${format}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(href), 10_000);
    },
  });
  const text = (key: string, placeholder: string) => <input aria-label={t("an.label_of", { name: placeholder })} className={`${compactCls} min-w-0 flex-1`} placeholder={placeholder} value={labels[key] ?? ""} onChange={(e) => setLabels({ ...labels, [key]: e.target.value })} />;
  return (
    <Modal open onOpenChange={(o) => !o && onClose()} title={t("an.figure")} wide>
      <div className="flex flex-col gap-5">
        <fieldset className="m-0 flex flex-col gap-2 border-0 p-0 text-sm">
          <legend className="mb-1 p-0 text-muted">{t("an.columns")}</legend>
          {hasInput && <div className="flex items-center gap-2"><input type="checkbox" aria-label={t("an.input")} className={check} checked={flags.show_input} onChange={(e) => setFlags({ ...flags, show_input: e.target.checked })} />{text("input", "Input")}</div>}
          {hasTruth && <div className="flex items-center gap-2"><input type="checkbox" aria-label={t("an.truth")} className={check} checked={flags.show_truth} onChange={(e) => setFlags({ ...flags, show_truth: e.target.checked })} />{text("truth", "Ground truth")}</div>}
          {data.models.map((m, i) => <div key={i} className="flex items-center gap-2"><input type="checkbox" aria-label={m.name} className={check} checked={columns.includes(i)} onChange={(e) => setColumns(e.target.checked ? [...columns, i].sort((a, b) => a - b) : columns.filter((c) => c !== i))} />{text(String(i), m.name)}</div>)}
        </fieldset>
        {picture && (
          <fieldset className="m-0 border-0 p-0">
            <legend className="mb-1 p-0 text-sm text-muted">{t("an.crop")}</legend>
            {rows.length > 1 && <select aria-label={t("an.crop_row")} className={`${compactCls} mb-2 max-w-full`} value={row} onChange={(e) => setRow(e.target.value)}>{rows.map((r) => <option key={r} value={r}>{r}{crops[r] ? " ✂" : ""}</option>)}</select>}
            <CropPicker key={row} src={api.fileUrl(jobId, picture)} value={crops[row] ?? null} onChange={(c) => setCrops((old) => { const { [row]: _gone, ...rest } = old; return c ? { ...rest, [row]: c } : rest; })} />
          </fieldset>)}
        <div className="grid gap-4 sm:grid-cols-3">
          <Field label={t("an.width")} htmlFor="fig-width"><input id="fig-width" type="number" min={26} max={1000} className={inputCls} value={width} onChange={(e) => setWidth(e.target.value)} /></Field>
          <Field label={t("an.dpi")} htmlFor="fig-dpi"><input id="fig-dpi" type="number" min={30} max={1200} className={inputCls} value={dpi} onChange={(e) => setDpi(e.target.value)} /></Field>
          <div className="flex flex-col justify-end gap-1 text-sm">
            <label className="flex items-center gap-2"><input type="checkbox" className={check} checked={flags.values} onChange={(e) => setFlags({ ...flags, values: e.target.checked })} />{t("an.with_values")}</label>
            <label className="flex items-center gap-2"><input type="checkbox" className={check} checked={flags.names} onChange={(e) => setFlags({ ...flags, names: e.target.checked })} />{t("an.with_names")}</label>
          </div>
        </div>
        {preview.error ? <ErrorBox error={preview.error} /> : url && <img src={url} alt={t("an.preview")} data-testid="figure-preview" className={clsx("w-full rounded-lg border border-line bg-white", preview.isFetching && "opacity-60")} />}
        {!preview.error && preview.data?.notes.map((n) => <p key={n} className="m-0 text-xs text-gold">{n}</p>)}
        {save.error && <ErrorBox error={save.error} />}
        <div className="flex flex-wrap justify-end gap-2">{(["pdf", "svg", "png"] as const).map((f) => <Button key={f} variant={f === "pdf" ? "primary" : "outline"} disabled={save.isPending || !!preview.error} onClick={() => save.mutate(f)}>{t("an.save_as", { format: f.toUpperCase() })}</Button>)}</div>
      </div>
    </Modal>
  );
}

export function PicturesView({ jobId, data, finished }: { jobId: number; data: Pictures; finished: boolean }) {
  const { t } = useTranslation();
  const [off, setOff] = useState<string[]>([]);
  const [figure, setFigure] = useState(false);
  const [big, setBig] = useState<{ image: string; title: string } | null>(null);
  const rows = data.rows.filter((r) => !off.includes(r.key)).map((r) => r.key);
  const heads = [...(data.rows.some((r) => r.input) ? [t("an.input")] : []), ...(data.rows.some((r) => r.truth) ? [t("an.truth")] : [])];
  const cells = (r: Pictures["rows"][number]) => [...(data.rows.some((x) => x.input) ? [r.input] : []), ...(data.rows.some((x) => x.truth) ? [r.truth] : []), ...r.models];
  const titles = [...heads, ...data.models.map((m) => m.name)];
  return (
    <Card title={t("an.pictures")} extra={<Button variant="primary" disabled={!finished || !rows.length} onClick={() => setFigure(true)}>{t("an.make_figure", { n: rows.length })}</Button>}>
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-separate border-spacing-1.5 text-sm" style={{ minWidth: 32 + titles.length * 134 }} data-testid="pictures">
          <thead><tr><th className="w-6"><span className="sr-only">{t("exp.select")}</span></th>{titles.map((n, i) => <th key={i} scope="col" className="pb-1 text-left align-bottom text-xs break-words font-medium text-muted">{n}{data.models[i - heads.length]?.scored_by && <span> · {data.models[i - heads.length].scored_by} {data.models[i - heads.length].better === "lower" ? "↓" : "↑"}</span>}</th>)}</tr></thead>
          <tbody>
            {data.rows.map((r) => (
              <tr key={r.key} className="align-top">
                <td><input type="checkbox" aria-label={r.key} className={check} checked={!off.includes(r.key)} onChange={(e) => setOff(e.target.checked ? off.filter((k) => k !== r.key) : [...off, r.key])} /></td>
                {cells(r).map((p, i) => (
                  <td key={i} className="break-words">
                    {p?.image ? <button type="button" className="block w-full" title={r.key} onClick={() => setBig({ image: p.image!, title: `${r.key} · ${titles[i]}` })}><img loading="lazy" src={api.fileUrl(jobId, p.image)} alt={`${r.key} · ${titles[i]}`} className="block w-full rounded-lg bg-inner" /></button> : !p?.text && <span className="text-muted">—</span>}
                    {p && (p.text || p.score != null) && <div className="mt-1 text-xs text-muted">{p.text}{p.score != null && <span className="block">{data.models[i - heads.length]?.scored_by} <span className="num text-text">{p.score.toFixed(3)}</span></span>}</div>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {data.left_out.length > 0 && <p className="mb-0 mt-2 text-xs text-gold">{t("an.left_out", { names: data.left_out.join(", ") })}</p>}
      {big && <Modal open onOpenChange={(o) => !o && setBig(null)} title={big.title} wide><img src={api.fileUrl(jobId, big.image)} alt={big.title} className="w-full" /></Modal>}
      {figure && <FigureDialog jobId={jobId} data={data} rows={rows} onClose={() => setFigure(false)} />}
    </Card>
  );
}

/** What an analysis has found, on its page. */
export function AnalysisView({ job }: { job: Job }) {
  const { t } = useTranslation();
  const live = ACTIVE.includes(job.status);
  const res = useQuery({ queryKey: ["analysis", job.id, job.status], queryFn: () => analysisApi.get(job.id), retry: false, refetchInterval: live ? 3000 : false, placeholderData: (old) => old });
  if (res.error) return <ErrorBox error={res.error} />;
  if (!res.data) return null;
  const a = res.data;
  if (!a.data) return job.status === "done" || job.status === "failed" ? null : <Card><p className="m-0 text-sm text-muted">{t("an.waiting")}</p></Card>;
  switch (a.spec.analysis) {
    case "robust": return <RobustView data={a.data as Robustness} />;
    case "explore": return <ExploreView jobId={job.id} data={a.data as Explored} />;
    case "profile": return <ProfileView data={a.data as Profiled} />;
    case "features": return <FeaturesView jobId={job.id} data={a.data as Features} />;
    default: return <PicturesView jobId={job.id} data={a.data as Pictures} finished={!live} />;
  }
}
