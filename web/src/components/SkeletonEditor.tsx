import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { ann } from "../lib/annotate";
import { editErrors, flipPairsByName, formatPairs, kpColor, parsePairs, skeletonErrors, type Skeleton } from "../lib/keypoints";
import { Button, Field, inputCls, textareaCls } from "./ui";

/** Edit a skeleton: keypoint names in order (one per line), drawn edges, left / right flip pairs and optional OKS
 * sigmas. Start from a template. With ``locked`` (the project already has instances) the editor warns about edits
 * that would move or remove stored points (the server refuses them). */
export function SkeletonEditor({ value, onChange, locked, idPrefix = "sk" }: {
  value: Skeleton; onChange: (s: Skeleton, errors: string[]) => void; locked?: Skeleton | null; idPrefix?: string;
}) {
  const { t } = useTranslation();
  const tpl = useQuery({ queryKey: ["ann", "skeleton-templates"], queryFn: ann.skeletonTemplates, staleTime: Infinity });
  const [names, setNames] = useState(value.keypoints.join("\n"));
  const [edges, setEdges] = useState(formatPairs(value.edges, value.keypoints));
  const [flips, setFlips] = useState(formatPairs(value.flip_pairs, value.keypoints));
  const [sigmas, setSigmas] = useState(value.sigmas ? value.sigmas.join(", ") : "");

  const build = (n = names, e = edges, f = flips, sg = sigmas) => {
    const kps = n.split("\n").map((x) => x.trim()).filter(Boolean);
    const pe = parsePairs(e, kps), pf = parsePairs(f, kps);
    const sig = sg.trim() ? sg.split(/[,\s]+/).filter(Boolean).map(Number) : null;
    const sk: Skeleton = { name: value.name, keypoints: kps, edges: pe.pairs, flip_pairs: pf.pairs, sigmas: sig };
    const errs = [...skeletonErrors(sk)];
    if (pe.unknown.length) errs.push(t("skeleton.unknown_names", { what: t("skeleton.edges"), names: pe.unknown.join(", ") }));
    if (pf.unknown.length) errs.push(t("skeleton.unknown_names", { what: t("skeleton.flip_pairs"), names: pf.unknown.join(", ") }));
    if (sig && sig.some((v) => !(v > 0))) errs.push(t("skeleton.bad_sigmas"));
    if (locked) errs.push(...editErrors(locked, sk));
    onChange(sk, errs);
  };
  useEffect(() => { build(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const apply = (s: Skeleton) => {
    const n = s.keypoints.join("\n"), e = formatPairs(s.edges, s.keypoints), f = formatPairs(s.flip_pairs, s.keypoints);
    const sg = s.sigmas ? s.sigmas.join(", ") : "";
    setNames(n); setEdges(e); setFlips(f); setSigmas(sg);
    build(n, e, f, sg);
  };
  const kps = names.split("\n").map((x) => x.trim()).filter(Boolean);

  return (
    <div className="flex flex-col gap-3" data-testid="skeleton-editor">
      {!locked && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-semibold">{t("skeleton.template")}</span>
          {Object.entries(tpl.data?.templates ?? {}).map(([k, s]) => (
            <Button key={k} variant="ghost" onClick={() => apply(s)} data-testid={`skeleton-template-${k}`}>
              {t(`skeleton.tpl_${k}`, { defaultValue: k })} ({s.keypoints.length})
            </Button>
          ))}
        </div>
      )}
      <div className="grid gap-3 sm:grid-cols-2">
        <Field label={t("skeleton.keypoints")} hint={t(locked ? "skeleton.keypoints_locked_hint" : "skeleton.keypoints_hint")} htmlFor={`${idPrefix}-names`}>
          <textarea id={`${idPrefix}-names`} rows={7} value={names} placeholder={"top\nleft\nright"} className={textareaCls}
            onChange={(e) => { setNames(e.target.value); build(e.target.value); }} />
        </Field>
        <div className="flex flex-col gap-1 text-xs">
          <span className="text-sm font-semibold">{t("skeleton.order")}</span>
          <ol className="m-0 max-h-44 list-none overflow-y-auto p-0">
            {kps.map((n, i) => (
              <li key={i} className="flex items-center gap-2 py-0.5">
                <span className="num w-5 text-right text-muted">{i + 1}</span>
                <span className="h-2.5 w-2.5 rounded-full border border-black/40" style={{ background: kpColor(i) }} />
                <span>{n}</span>
                {locked && locked.keypoints[i] && locked.keypoints[i] !== n && <span className="text-gold">← {locked.keypoints[i]}</span>}
              </li>
            ))}
          </ol>
        </div>
      </div>
      <Field label={t("skeleton.edges")} hint={t("skeleton.edges_hint")} htmlFor={`${idPrefix}-edges`}>
        <textarea id={`${idPrefix}-edges`} rows={2} value={edges} placeholder="top-left, top-right" className={textareaCls}
          onChange={(e) => { setEdges(e.target.value); build(undefined, e.target.value); }} />
      </Field>
      <Field label={t("skeleton.flip_pairs")} hint={t("skeleton.flip_pairs_hint")} htmlFor={`${idPrefix}-flip`}>
        <div className="flex gap-2">
          <input id={`${idPrefix}-flip`} value={flips} placeholder="left-right" className={inputCls}
            onChange={(e) => { setFlips(e.target.value); build(undefined, undefined, e.target.value); }} />
          <Button variant="ghost" onClick={() => {
            const f = formatPairs(flipPairsByName(kps), kps);
            setFlips(f); build(undefined, undefined, f);
          }}>{t("skeleton.detect_pairs")}</Button>
        </div>
      </Field>
      <Field label={t("skeleton.sigmas")} hint={t("skeleton.sigmas_hint")} htmlFor={`${idPrefix}-sigmas`}>
        <input id={`${idPrefix}-sigmas`} value={sigmas} placeholder="0.025, 0.035, …" className={inputCls}
          onChange={(e) => { setSigmas(e.target.value); build(undefined, undefined, undefined, e.target.value); }} />
      </Field>
    </div>
  );
}
