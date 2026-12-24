// One 3-D picture: files, and the cameras of a scene. Several with the same `link` look from the same place.
import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { scenesApi, sourceName, upOf, type Packed, type Scene, type SceneView, type Source } from "../lib/scenes";
import type { Pose, Vec, Viewer } from "../lib/viewer3d";
import { ErrorBox, compactCls } from "./ui";

/** Views that move together. */
export class Link {
  pose: Pose | null = null;
  private all = new Set<(p: Pose) => void>();
  join(fn: (p: Pose) => void) { this.all.add(fn); return () => { this.all.delete(fn); }; }
  move(p: Pose, by: (p: Pose) => void) { this.pose = p; this.all.forEach((fn) => { if (fn !== by) fn(p); }); }
}

const UPS: Record<string, Vec> = { "+Y": [0, 1, 0], "+Z": [0, 0, 1], "-Y": [0, -1, 0], "-Z": [0, 0, -1], "+X": [1, 0, 0], "-X": [-1, 0, 0] };

interface Props {
  sources?: Source[];
  scene?: Scene | null;
  snapshot?: string;
  link?: Link;
  title?: string;
  selected?: string | null;
  through?: { view: SceneView } | null; // a new object moves the camera there
  onPick?: (name: string) => void;
  className?: string;
}

const NONE: Source[] = [];

export function Shape3D({ sources = NONE, scene = null, snapshot, link, title, selected = null, through = null, onPick, className }: Props) {
  const { t } = useTranslation();
  const box = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const [state, setState] = useState<"start" | "ready" | "nogl">("start");
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const [facts, setFacts] = useState<Packed[]>([]);
  const [up, setUp] = useState("");
  const [size, setSize] = useState(2);
  const [frames, setFrames] = useState(true);
  const [extent, setExtent] = useState<{ center: Vec; radius: number; up: Vec } | null>(null);
  const pick = useRef(onPick);
  pick.current = onPick;

  useEffect(() => { // the drawing code is large: it comes only when it is needed
    let gone = false;
    void import("../lib/viewer3d").then(({ Viewer: Made, webgl }) => {
      if (gone || !box.current) return;
      if (!webgl()) return setState("nogl");
      try {
        viewer.current = new Made(box.current);
      } catch {
        return setState("nogl");
      }
      viewer.current.onPick = (name) => pick.current?.(name);
      setState("ready");
    }).catch((e: unknown) => { if (!gone) setError(e); });
    return () => { gone = true; viewer.current?.dispose(); viewer.current = null; };
  }, []);

  useEffect(() => {
    const v = viewer.current;
    if (!v || !link) return;
    const follow = (p: Pose) => v.setPose(p);
    v.onMove = (p) => link.move(p, follow);
    return link.join(follow);
  }, [link, state]);

  const key = JSON.stringify(sources), sceneKey = scene ? `${scene.name}/${snapshot ?? ""}/${scene.points}` : "";
  useEffect(() => {
    const v = viewer.current;
    if (state !== "ready" || !v) return;
    let gone = false;
    setError(null); setLoading(true); setFacts([]);
    v.clear();
    const load = async () => {
      const found: Packed[] = [];
      if (scene?.points) {
        const p = await scenesApi.points(scene.name, snapshot);
        if (gone) return;
        v.add(p); found.push(p);
      }
      for (const s of JSON.parse(key) as Source[]) {
        const p = await scenesApi.shape(s);
        // a GLB comes with its pictures if it is small enough to be sent as it is
        const raw = /\.glb$/i.test(sourceName(s)) && p.shown === "all" ? await scenesApi.raw(s).catch(() => null) : null;
        if (gone) return;
        if (!raw || !(await v.addGlb(raw).then(() => true, () => false))) v.add(p);
        found.push(p);
      }
      if (gone) return;
      setFacts(found);
      const first = found.find((p) => p.kind !== "points") ?? found[0];
      const z = sources.length > 0 && !/\.(glb|gltf)$/i.test(sourceName(sources[0]));
      const e = scene ? { center: scene.center as Vec, radius: scene.radius, up: upOf(scene.views) }
        : { center: first?.center ?? [0, 0, 0] as Vec, radius: first?.radius ?? 1, up: (z ? [0, 0, 1] : [0, 1, 0]) as Vec };
      setExtent(e);
      v.frameAll(e.center, e.radius, e.up);
      if (link?.pose) v.setPose(link.pose);
    };
    void load().catch((e: unknown) => { if (!gone) setError(e); }).finally(() => { if (!gone) setLoading(false); });
    return () => { gone = true; };
  }, [state, key, sceneKey]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { if (state === "ready" && scene) viewer.current?.setCameras(scene.views, scene.cameras, scene.radius, selected); }, [state, scene, selected]);
  useEffect(() => { if (state === "ready" && scene && through) viewer.current?.through(through.view, scene.cameras[through.view.camera]); }, [state, through]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { viewer.current?.setPointSize(size); }, [size, state, facts]);
  useEffect(() => { viewer.current?.showCameras(frames); }, [frames, state]);

  const reset = (axis = up) => { if (extent) viewer.current?.frameAll(extent.center, extent.radius, axis ? UPS[axis] : extent.up); };
  const points = facts.some((p) => p.kind === "points" || p.shown === "surface points");
  return (
    <section aria-label={title ?? t("three.title")} className={clsx("flex min-w-0 flex-col gap-2", className)}>
      {title && <h3 className="m-0 truncate text-sm font-semibold" title={title}>{title}</h3>}
      <div className="relative min-h-0 flex-1 overflow-hidden rounded-lg border border-line bg-inner" data-testid="shape3d" data-state={state === "nogl" ? "nogl" : error ? "error" : loading ? "loading" : "ready"}>
        <div ref={box} className="absolute inset-0" />
        {state === "nogl" ? <p role="alert" className="absolute inset-0 m-0 grid place-items-center p-6 text-center text-sm text-muted">{t("three.nogl")}</p>
          : error ? <div className="absolute inset-x-3 top-3"><ErrorBox error={error} /></div>
            : loading && <p className="absolute inset-0 m-0 grid place-items-center text-sm text-muted">{t("common.loading")}</p>}
      </div>
      {state !== "nogl" && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
          <button type="button" className={compactCls} onClick={() => reset()}>{t("three.all")}</button>
          <label className="flex items-center gap-1.5">{t("three.up")}
            <select className={compactCls} value={up} onChange={(e) => { setUp(e.target.value); reset(e.target.value); }}><option value="">{t("three.auto")}</option>{Object.keys(UPS).map((k) => <option key={k}>{k}</option>)}</select>
          </label>
          {points && <label className="flex items-center gap-1.5">{t("three.size")}<input type="range" min={1} max={8} step={0.5} value={size} onChange={(e) => setSize(Number(e.target.value))} /></label>}
          {scene && <label className="flex items-center gap-1.5"><input type="checkbox" checked={frames} onChange={(e) => setFrames(e.target.checked)} />{t("three.cameras")}</label>}
          <span>{t("three.how")}</span>
        </div>
      )}
      {facts.map((p, i) => (
        <p key={i} className="m-0 text-xs text-muted" data-testid="shape-facts">
          {p.name && <span className="text-text">{p.name} · </span>}{t(`three.n_${p.kind}`, { n: p.total.toLocaleString() })}
          {p.shown !== "all" && <strong className="text-gold"> {t(p.shown === "part" ? "three.part" : "three.surface", { n: p.count.toLocaleString() })}</strong>}
          {p.note && ` · ${p.note}`}
        </p>
      ))}
    </section>
  );
}
