import "@xyflow/react/dist/style.css";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Background, Controls, Handle, MiniMap, Position, ReactFlow, ReactFlowProvider, useNodesStore, useReactFlow,
  type Connection, type Edge, type Node, type NodeProps, type OnEdgesChange, type OnNodesChange,
} from "@xyflow/react";
import clsx from "clsx";
import { memo, useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { usePageCommands, type PaletteItem } from "../components/CommandPalette";
import { Modal } from "../components/Modal";
import { Button, ErrorBox, Field, Loading, Tag, compactCls, inputCls, textareaCls } from "../components/ui";
import { api, type Component, type GraphInfo, type GraphNode, type SchemaProp } from "../lib/api";
import { fmtParams } from "../lib/format";
import {
  addNode, autoLayout, connect, copyNodes, createsCycle, disconnect, groupNote, moveInput, parseDoc, pasteNodes, removeNodes, renameNode,
  toYaml, updateNode, type Clip, type GDoc, type GNode,
} from "../lib/graph";
import { useTheme } from "../lib/theme";

const GROUPS = ["backbone", "neck", "head"];
const GROUP_COLOR: Record<string, string> = { backbone: "var(--blue)", neck: "var(--accent)", head: "var(--gold)" };
// tasks a graph can declare (cvlib/tasks.py); the task decides which criterion, postprocess and metrics apply
const TASKS = ["detect", "instance_seg"];
const EMPTY: GDoc = { name: "new_model", task: "detect", scale: { depth: 1, width: 1 }, inputs: [{ id: "image", channels: 3 }], nodes: [], outputs: [], layout: { image: [0, 0] } };

interface CompData extends Record<string, unknown> { node: GNode; comp?: Component; info?: GraphNode; issues: string[]; output: boolean }
interface InputData extends Record<string, unknown> { id: string; channels: number }

/** The first spot right of ``at`` that no node occupies (nodes are about 180 x 60). */
const freeSpot = (layout: GDoc["layout"], at: [number, number]): [number, number] => {
  const taken = Object.values(layout);
  let [x, y] = at;
  while (taken.some(([tx, ty]) => Math.abs(tx - x) < 190 && Math.abs(ty - y) < 70)) x += 210;
  return [x, y];
};

const shapeText = (n?: GraphNode) => n?.out_shapes?.map((s) => `${s.channels}×/${s.stride}`).join(", ");

const CompNode = memo(function CompNode({ data, selected }: NodeProps<Node<CompData>>) {
  const { node, comp, info, issues, output } = data;
  const variadic = comp?.ports_in === "*";
  const fixed = typeof comp?.ports_in === "number" ? comp.ports_in : 1;
  const handles = Math.max(node.in.length, variadic ? node.in.length : fixed);
  const slots = handles + (variadic || node.in.length < fixed ? (variadic ? 1 : 0) : 0);
  const color = GROUP_COLOR[node.group ?? ""] ?? "var(--muted)";
  return (
    <div className={clsx("min-w-[150px] rounded-lg border bg-panel px-3 py-2 text-xs shadow", issues.length ? "border-red" : selected ? "border-accent" : "border-line2")}
      style={{ borderTop: `4px solid ${issues.length ? "var(--red)" : color}` }} title={issues.join("\n") || comp?.doc}>
      {Array.from({ length: Math.max(slots, 1) }, (_, i) => (
        <Handle key={i} id={i < handles ? `in-${i}` : "in-new"} type="target" position={Position.Top}
          style={{ left: `${((i + 1) / (Math.max(slots, 1) + 1)) * 100}%`, background: i < node.in.length ? "var(--text)" : "transparent", border: "1.5px solid var(--muted)" }} />
      ))}
      <div className="flex items-center gap-1.5">
        <span className="font-bold text-text">{node.type}</span>
        {output && <span className="rounded bg-gold-soft px-1 text-[10px] text-gold">out</span>}
      </div>
      <div className="font-mono text-[11px] text-muted">{node.id}</div>
      <div className="num mt-0.5 flex gap-2 text-[11px]">
        <span className="text-accent">{shapeText(info) ?? "—"}</span>
        {info?.params != null && <span className="text-muted">{fmtParams(info.params)}</span>}
      </div>
      <Handle id="out" type="source" position={Position.Bottom} style={{ background: "var(--accent)" }} />
    </div>
  );
});

const InputNode = memo(function InputNode({ data, selected }: NodeProps<Node<InputData>>) {
  return (
    <div className={clsx("rounded-full border bg-inner px-4 py-2 text-xs", selected ? "border-accent" : "border-line2")}>
      <span className="font-bold">{data.id}</span> <span className="text-muted">{data.channels} ch</span>
      <Handle id="out" type="source" position={Position.Bottom} style={{ background: "var(--accent)" }} />
    </div>
  );
});

interface GroupData extends Record<string, unknown> { group: string; note: string }

/** A labelled frame behind the nodes of one group; it takes no pointer events. */
const GroupBox = memo(function GroupBox({ data }: NodeProps<Node<GroupData>>) {
  const { t } = useTranslation();
  const color = GROUP_COLOR[data.group] ?? "var(--muted)";
  const name = t(`group.${data.group}`, { defaultValue: data.group });
  // the YAML rule comment ("backbone (ResNet-18-vd)", "hybrid encoder") adds detail to the label
  const extra = (data.note.toLowerCase().startsWith(data.group) ? data.note.slice(data.group.length).trim() : data.note).replace(/^\((.*)\)$/, "$1");
  return (
    <div className="h-full w-full rounded-xl border-[1.5px] border-dashed" style={{ borderColor: `color-mix(in srgb, ${color} 55%, transparent)`, background: `color-mix(in srgb, ${color} 5%, transparent)` }}>
      <div className="truncate px-2.5 pt-1 text-[11px] font-bold tracking-wider uppercase" style={{ color }}>
        {name}{extra && <span className="font-normal tracking-normal normal-case text-muted"> · {extra}</span>}
      </div>
    </div>
  );
});

const NODE_TYPES = { comp: CompNode, graphInput: InputNode, groupBox: GroupBox };
const GROUP_PREFIX = "__group:";
const CLIP_KEY = "cvlib.editor.clip";

function readClip(): Clip | null {
  try {
    const c = JSON.parse(localStorage.getItem(CLIP_KEY) ?? "null") as Clip | null;
    return c && Array.isArray(c.nodes) && c.nodes.length ? c : null;
  } catch {
    return null;
  }
}

export function Editor() {
  return <ReactFlowProvider><EditorInner /></ReactFlowProvider>;
}

function EditorInner() {
  const { t } = useTranslation();
  const [params] = useSearchParams();
  const source = params.get("graph");
  const navigate = useNavigate();
  const theme = useTheme((s) => s.theme);
  const rf = useReactFlow();

  const raw = useQuery({ queryKey: ["graph-raw", source], queryFn: () => api.graphRaw(source!), enabled: !!source, staleTime: Infinity, retry: false });
  const comps = useQuery({ queryKey: ["components"], queryFn: api.components, staleTime: Infinity });
  const compByName = useMemo(() => new Map((comps.data ?? []).map((c) => [c.name, c])), [comps.data]);

  const [doc, setDoc] = useState<GDoc | null>(null);
  const [past, setPast] = useState<GDoc[]>([]);
  const [future, setFuture] = useState<GDoc[]>([]);
  const [dirty, setDirty] = useState(false);
  const [picked, setPicked] = useState<string[]>([]);
  const [pickedEdges, setPickedEdges] = useState<string[]>([]);
  const sel = picked.length === 1 ? picked[0] : null;
  const setSel = useCallback((id: string | null) => { setPicked(id ? [id] : []); setPickedEdges([]); }, []);
  const [showGroups, setShowGroups] = useState(true);
  const pasteCount = useRef(0);
  const [scale, setScale] = useState("");
  const [yamlOpen, setYamlOpen] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [dialog, setDialog] = useState<"save" | "train" | null>(null);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [drag, setDrag] = useState<Record<string, { x: number; y: number }>>({});

  useEffect(() => {
    if (doc) return;
    if (!source) { setDoc(EMPTY); return; }
    if (raw.data == null) return;
    try {
      const d = parseDoc(raw.data);
      setDoc(Object.keys(d.layout).length ? d : { ...d, layout: autoLayout(d) });
    } catch (e) {
      setLoadError((e as Error).message);
    }
  }, [raw.data, source, doc]);
  useEffect(() => {
    if (doc && !scale && doc.scales) setScale(Object.keys(doc.scales).includes("s") ? "s" : Object.keys(doc.scales)[0] ?? "");
  }, [doc, scale]);

  const edit = useCallback((fn: (d: GDoc) => GDoc) => {
    setDoc((d) => {
      if (!d) return d;
      let next: GDoc;
      try {
        next = fn(d);
      } catch (e) {
        window.alert((e as Error).message);
        return d;
      }
      if (next === d) return d;
      setPast((p) => [...p, d].slice(-200));
      setFuture([]);
      setDirty(true);
      return next;
    });
  }, []);
  const undo = () => { if (!past.length || !doc) return; setFuture((f) => [doc, ...f]); setDoc(past[past.length - 1]); setPast((p) => p.slice(0, -1)); setDirty(true); };
  const redo = () => { if (!future.length || !doc) return; setPast((p) => [...p, doc]); setDoc(future[0]); setFuture((f) => f.slice(1)); setDirty(true); };

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // ------------------------------------------------------------------ live validation
  const yamlText = useMemo(() => (doc ? toYaml(doc) : ""), [doc]);
  const [checked, setChecked] = useState("");
  useEffect(() => {
    const h = window.setTimeout(() => setChecked(yamlText), 350);
    return () => window.clearTimeout(h);
  }, [yamlText]);
  const check = useQuery({
    queryKey: ["graph-check", checked, scale],
    queryFn: () => api.validateGraph(checked, scale || null, true),
    enabled: !!checked,
    placeholderData: (prev) => prev,
  });
  const info: GraphInfo | undefined = check.data;
  const infoById = useMemo(() => new Map((info?.nodes ?? []).map((n) => [n.id, n])), [info]);
  const issuesById = useMemo(() => {
    const m = new Map<string, string[]>();
    for (const i of info?.issues ?? []) if (i.node) m.set(i.node, [...(m.get(i.node) ?? []), i.message]);
    return m;
  }, [info]);
  const globalIssues = (info?.issues ?? []).filter((i) => !i.node || !infoById.has(i.node));

  // ------------------------------------------------------------------ flow nodes / edges
  // measured node sizes, as a string so that the selector only changes when a size does
  const sizeKey = useNodesStore((s) => {
    let k = "";
    for (const n of s.nodeLookup.values()) if (n.type !== "groupBox" && n.measured.width && n.measured.height) k += `${n.id}=${Math.round(n.measured.width)}x${Math.round(n.measured.height)};`;
    return k;
  });
  const pos = useCallback((id: string) => drag[id] ?? (doc?.layout[id] ? { x: doc.layout[id][0], y: doc.layout[id][1] } : { x: 0, y: 0 }), [doc, drag]);
  // node objects must not depend on measured sizes: a new object is measured again
  const flowNodes = useMemo<Node[]>(() => {
    if (!doc) return [];
    const chosen = new Set(picked);
    return [
      ...doc.inputs.map((i) => ({ id: i.id, type: "graphInput", position: pos(i.id), data: { id: i.id, channels: i.channels } as InputData, selected: chosen.has(i.id), deletable: false })),
      ...doc.nodes.map((n) => ({
        id: n.id, type: "comp", position: pos(n.id), selected: chosen.has(n.id),
        data: { node: n, comp: compByName.get(n.type), info: infoById.get(n.id), issues: issuesById.get(n.id) ?? [], output: doc.outputs.includes(n.id) } as CompData,
      })),
    ];
  }, [doc, pos, picked, compByName, infoById, issuesById]);
  const boxes = useMemo<Node[]>(() => {
    if (!doc || !showGroups) return [];
    const sizes = new Map(sizeKey.split(";").filter(Boolean).map((e) => {
      const [id, wh] = e.split("=");
      const [w, h] = wh.split("x").map(Number);
      return [id, { w, h }];
    }));
    const byGroup = new Map<string, GNode[]>();
    for (const n of doc.nodes) if (n.group) byGroup.set(n.group, [...(byGroup.get(n.group) ?? []), n]);
    return [...byGroup].map(([g, ns]) => {
      const pad = 18;
      const rects = ns.map((n) => ({ ...pos(n.id), ...(sizes.get(n.id) ?? { w: 160, h: 64 }) }));
      const x0 = Math.min(...rects.map((r) => r.x)) - pad, y0 = Math.min(...rects.map((r) => r.y)) - pad - 20;
      const x1 = Math.max(...rects.map((r) => r.x + r.w)) + pad, y1 = Math.max(...rects.map((r) => r.y + r.h)) + pad;
      return {
        id: GROUP_PREFIX + g, type: "groupBox", position: { x: x0, y: y0 }, data: { group: g, note: groupNote(doc, g) } as GroupData,
        style: { width: x1 - x0, height: y1 - y0, pointerEvents: "none" as const },
        selectable: false, draggable: false, focusable: false, deletable: false, connectable: false,
      };
    });
  }, [doc, pos, sizeKey, showGroups]);
  const nodes = useMemo(() => [...boxes, ...flowNodes], [boxes, flowNodes]);
  const edges = useMemo<Edge[]>(() => (doc?.nodes ?? []).flatMap((n) => n.in.map((src, i) => {
    const id = `${src}->${n.id}#${i}`;
    const on = pickedEdges.includes(id);
    return {
    id, source: src, target: n.id, sourceHandle: "out", targetHandle: `in-${i}`, selected: on,
    label: n.in.length > 1 ? String(i) : undefined, style: { stroke: on ? "var(--accent)" : "var(--line2)", strokeWidth: on ? 2.5 : 1.5 },
    labelStyle: { fill: "var(--muted)", fontSize: 10 }, labelBgStyle: { fill: "var(--panel)" },
    };
  })), [doc, pickedEdges]);

  const dragRef = useRef<Record<string, { x: number; y: number }>>({});
  const onNodesChange = useCallback<OnNodesChange>((changes) => {
    const moves: Record<string, { x: number; y: number }> = {};
    let done = false;
    const removed: string[] = [];
    const selects = changes.getByType("select");
    if (selects.length) {
      setPicked((p) => {
        const s = new Set(p);
        for (const c of selects) if (!c.id.startsWith(GROUP_PREFIX)) (c.selected ? s.add(c.id) : s.delete(c.id));
        return s.size === p.length && p.every((x) => s.has(x)) ? p : [...s];
      });
    }
    for (const c of changes) {
      if (c.type === "position" && c.position) moves[c.id] = c.position;
      if (c.type === "position" && !c.dragging) done = true;
      if (c.type === "remove") removed.push(c.id);
    }
    if (Object.keys(moves).length) {
      dragRef.current = { ...dragRef.current, ...moves };
      setDrag(dragRef.current);
    }
    if (done) {
      const final = dragRef.current;
      dragRef.current = {};
      setDrag({});
      if (Object.keys(final).length) {
        const entries = Object.entries(final).map(([k, p]) => [k, [p.x, p.y] as [number, number]]);
        edit((doc) => ({ ...doc, layout: { ...doc.layout, ...Object.fromEntries(entries) } }));
      }
    }
    if (removed.length) { edit((d) => removeNodes(d, removed)); setSel(null); }
  }, [edit, setSel]);

  const onEdgesChange = useCallback<OnEdgesChange>((changes) => {
    const selects = changes.getByType("select");
    if (selects.length) {
      setPickedEdges((p) => {
        const s = new Set(p);
        for (const c of selects) (c.selected ? s.add(c.id) : s.delete(c.id));
        return [...s];
      });
    }
    const rm = changes.getByType("remove").map((c) => {
      const m = /^(.+)->(.+)#(\d+)$/.exec(c.id)!;
      return { source: m[1], target: m[2], index: Number(m[3]) };
    }).sort((a, b) => b.index - a.index);
    // deleting nodes also removes their edges, after removeNodes already dropped those inputs,
    // so an edge is only cut while its input slot still holds the same source
    if (rm.length) {
      edit((d) => rm.reduce((acc, r) => (acc.nodes.find((n) => n.id === r.target)?.in[r.index] === r.source ? disconnect(acc, r.target, r.index) : acc), d));
      setPickedEdges([]);
    }
  }, [edit]);

  const valid = useCallback((c: Connection | Edge) => !!doc && !!c.source && !!c.target && c.source !== c.target && !createsCycle(doc, c.source, c.target)
    && !doc.inputs.some((i) => i.id === c.target), [doc]);
  const onConnect = useCallback((c: Connection) => {
    if (!valid(c)) return;
    const m = /^in-(\d+)$/.exec(c.targetHandle ?? "");
    edit((d) => connect(d, c.source!, c.target!, m ? Number(m[1]) : null));
  }, [edit, valid]);

  const add = useCallback((type: string, screen?: { x: number; y: number }) => {
    const comp = compByName.get(type);
    const el = document.querySelector(".react-flow");
    const r = el?.getBoundingClientRect();
    const at = rf.screenToFlowPosition(screen ?? { x: (r?.left ?? 0) + (r?.width ?? 800) / 2, y: (r?.top ?? 0) + (r?.height ?? 600) / 2 });
    const group = comp && GROUPS.includes(comp.category) ? comp.category : null;
    let id = "";
    edit((d) => {
      // connect the selected node to the new one, which is how chains are usually built
      const from = sel && sel !== id ? [sel] : [];
      const below = !screen && sel && d.layout[sel] ? freeSpot(d.layout, [d.layout[sel][0], d.layout[sel][1] + 96]) : null;
      const [next, nid] = addNode(d, type, group ?? (d.nodes.find((n) => n.id === sel)?.group ?? null), below ?? [at.x, at.y], from);
      id = nid;
      return next;
    });
    window.setTimeout(() => setSel(id), 0);
  }, [compByName, edit, rf, sel, setSel]);

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    const type = e.dataTransfer.getData("application/x-cvlib-component");
    if (type) add(type, { x: e.clientX, y: e.clientY });
  };

  const compPicked = useMemo(() => picked.filter((id) => doc?.nodes.some((n) => n.id === id)), [picked, doc]);
  const copy = useCallback(() => {
    if (!doc || !compPicked.length) return false;
    localStorage.setItem(CLIP_KEY, JSON.stringify(copyNodes(doc, compPicked)));
    pasteCount.current = 0;
    return true;
  }, [doc, compPicked]);
  const paste = useCallback((clip: Clip | null = readClip()) => {
    if (!clip) return;
    pasteCount.current += 1;
    const step = 40 * pasteCount.current;
    let ids: string[] = [];
    edit((d) => {
      const [next, nids] = pasteNodes(d, clip, [step, step]);
      ids = nids;
      return next;
    });
    window.setTimeout(() => { setPicked(ids); setPickedEdges([]); }, 0);
  }, [edit]);
  const removePicked = useCallback(() => {
    if (!compPicked.length) return;
    edit((d) => removeNodes(d, compPicked));
    setSel(null);
  }, [edit, compPicked, setSel]);
  const duplicate = useCallback(() => { if (doc && compPicked.length) { pasteCount.current = 0; paste(copyNodes(doc, compPicked)); } }, [doc, compPicked, paste]);
  const selectAll = useCallback(() => { if (doc) { setPicked(doc.nodes.map((n) => n.id)); setPickedEdges([]); } }, [doc]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); (document.activeElement as HTMLElement | null)?.blur(); setDialog("save"); return; }
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); if (e.shiftKey) redo(); else undo(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c" && copy()) e.preventDefault();
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "x" && copy()) { e.preventDefault(); removePicked(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "v") { e.preventDefault(); paste(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d") { e.preventDefault(); duplicate(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") { e.preventDefault(); selectAll(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const commands = useMemo<PaletteItem[]>(() => {
    const g = t("editor.title");
    return [
      { id: "ed:layout", group: g, label: t("editor.auto_layout"), run: () => edit((d) => ({ ...d, layout: autoLayout(d) })) },
      { id: "ed:yaml", group: g, label: t("editor.yaml"), run: () => setYamlOpen((v) => !v) },
      { id: "ed:groups", group: g, label: t("editor.groups"), run: () => setShowGroups((v) => !v) },
      { id: "ed:paste", group: g, label: t("editor.paste"), hint: "Ctrl V", run: () => paste() },
      { id: "ed:all", group: g, label: t("editor.select_all"), hint: "Ctrl A", run: selectAll },
      { id: "ed:save", group: g, label: t("editor.save"), hint: "Ctrl S", run: () => setDialog("save") },
      { id: "ed:train", group: g, label: t("editor.train"), run: () => setDialog("train") },
      ...(comps.data ?? []).map((c) => ({ id: `ed:add:${c.name}`, group: t("editor.add"), label: c.name, hint: c.category, run: () => add(c.name) })),
    ];
  }, [t, comps.data, edit, add, paste, selectAll]);
  usePageCommands("editor", commands);

  if (loadError || raw.error) return <div className="p-6"><ErrorBox error={loadError ?? raw.error} onRetry={raw.error ? () => void raw.refetch() : undefined} /></div>;
  if (!doc || comps.isLoading) return <div className="p-6"><Loading /></div>;

  const selNode = doc.nodes.find((n) => n.id === sel);
  const scales = Object.keys(doc.scales ?? {});

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to={source ? `/models/${source}` : "/models"} className="shrink-0 text-sm no-underline">← {t("models.title")}</Link>
        <span className="truncate text-sm font-bold">{doc.name}</span>
        <span className="truncate text-xs text-muted">{savedId ?? source ?? t("editor.unsaved_new")}{dirty ? " •" : ""}</span>
        <div className="flex-1" />
        {info && (
          <span className={clsx("text-xs", info.valid ? "text-accent" : "text-red")} role="status">
            {info.valid ? t("editor.valid") : t("editor.n_issues", { count: info.issues.length })}
            {info.total_params != null && <span className="num text-muted"> · {fmtParams(info.total_params)}</span>}
          </span>
        )}
        {scales.length > 0 && (
          <select aria-label={t("models.scale")} value={scale} onChange={(e) => setScale(e.target.value)} className={compactCls}>
            {scales.map((s) => <option key={s}>{s}</option>)}
          </select>
        )}
        <button type="button" onClick={undo} disabled={!past.length} title="Ctrl Z" className={clsx(compactCls, "disabled:opacity-40")}>{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!future.length} title="Ctrl Shift Z" className={clsx(compactCls, "disabled:opacity-40")}>{t("annotate.redo")}</button>
        <button type="button" onClick={() => edit((d) => ({ ...d, layout: autoLayout(d) }))} className={compactCls}>{t("editor.auto_layout")}</button>
        <button type="button" onClick={() => setShowGroups((v) => !v)} aria-pressed={showGroups} className={clsx(compactCls, showGroups && "border-accent text-accent")}>{t("editor.groups")}</button>
        <button type="button" onClick={() => setYamlOpen((v) => !v)} aria-pressed={yamlOpen} className={clsx(compactCls, yamlOpen && "border-accent text-accent")}>YAML</button>
        <button type="button" onClick={() => setDialog("save")} className={compactCls}>{t("editor.save")}</button>
        <button type="button" onClick={() => setDialog("train")} className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("editor.train")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        <PalettePanel comps={comps.data ?? []} onAdd={(c) => add(c)} />
        <div className="relative min-w-0 flex-1" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
          <ReactFlow
            nodes={nodes} edges={edges} nodeTypes={NODE_TYPES} forceColorMode={theme}
            onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onConnect={onConnect} isValidConnection={valid}
            multiSelectionKeyCode={["Shift", "Control", "Meta"]} selectionKeyCode="Shift" elevateEdgesOnSelect={false}
            deleteKeyCode={["Delete", "Backspace"]} fitView minZoom={0.1} proOptions={{ hideAttribution: true }}
          >
            <Background gap={24} size={1} />
            <Controls showInteractive={false} />
            <MiniMap pannable zoomable nodeColor={(n) => (n.type === "groupBox" ? "transparent" : GROUP_COLOR[(n.data as CompData).node?.group ?? ""] ?? "var(--muted)")} style={{ background: "var(--inner)" }} />
          </ReactFlow>
          {globalIssues.length > 0 && (
            <div role="alert" className="absolute top-2 left-2 max-w-[60%] rounded-lg bg-red-soft px-3 py-2 text-xs text-red">{globalIssues.map((i, k) => <div key={k}>{i.message}</div>)}</div>
          )}
          {!doc.nodes.length && <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-muted">{t("editor.empty_hint")}</div>}
        </div>
        <aside className="flex w-80 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel">
          {yamlOpen ? <YamlPanel text={yamlText} onApply={(d) => edit(() => d)} /> : selNode ? (
            <Inspector key={selNode.id} doc={doc} node={selNode} comp={compByName.get(selNode.type)} comps={comps.data ?? []} info={infoById.get(selNode.id)}
              issues={issuesById.get(selNode.id) ?? []} edit={edit} onRenamed={setSel} onDelete={() => { edit((d) => removeNodes(d, [selNode.id])); setSel(null); }} />
          ) : compPicked.length > 1 ? (
            <SelectionPanel count={compPicked.length} onCopy={copy} onDuplicate={duplicate} onDelete={removePicked}
              groups={GROUPS} onGroup={(g) => edit((d) => ({ ...d, nodes: d.nodes.map((n) => (compPicked.includes(n.id) ? { ...n, group: g || null } : n)) }))} />
          ) : <GraphPanel doc={doc} info={info} edit={edit} onPick={setSel} />}
        </aside>
      </div>
      <SaveDialog open={dialog === "save"} onClose={() => setDialog(null)} doc={doc} yaml={yamlText} source={source}
        onSaved={(id) => { setSavedId(id); setDirty(false); }} />
      <TrainDialog open={dialog === "train"} onClose={() => setDialog(null)} issues={info?.issues.length ?? 0} graphId={savedId} source={source} task={doc?.task ?? "detect"} dirty={dirty || !savedId}
        onNeedSave={() => setDialog("save")} onQueued={(rid) => navigate(`/experiments?new=${encodeURIComponent(rid)}`)} />
    </div>
  );
}

function PalettePanel({ comps, onAdd }: { comps: Component[]; onAdd: (name: string) => void }) {
  const { t } = useTranslation();
  const [q, setQ] = useState("");
  const groups = useMemo(() => {
    const m = new Map<string, Component[]>();
    for (const c of comps) if (!q || `${c.name} ${c.doc}`.toLowerCase().includes(q.toLowerCase())) m.set(c.category, [...(m.get(c.category) ?? []), c]);
    return [...m.entries()].sort(([a], [b]) => (GROUPS.indexOf(a) + 10) % 13 - (GROUPS.indexOf(b) + 10) % 13 || a.localeCompare(b));
  }, [comps, q]);
  return (
    <aside className="flex w-52 shrink-0 flex-col border-r border-line bg-panel" aria-label={t("editor.components")}>
      <div className="p-2"><input value={q} onChange={(e) => setQ(e.target.value)} placeholder={t("editor.search")} aria-label={t("editor.search")} className={clsx(compactCls, "w-full")} /></div>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        {groups.map(([cat, cs]) => (
          <div key={cat} className="mb-2">
            <div className="px-1 py-1 text-[11px] font-bold tracking-wider text-muted uppercase">{t(`group.${cat}`, { defaultValue: cat })}</div>
            {cs.map((c) => (
              <button key={c.name} type="button" draggable onDragStart={(e) => e.dataTransfer.setData("application/x-cvlib-component", c.name)}
                onClick={() => onAdd(c.name)} title={c.doc} className="flex h-8 w-full items-center gap-2 rounded-md px-2 text-left text-[13px] hover:bg-hover">
                <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: GROUP_COLOR[cat] ?? "var(--muted)" }} />
                <span className="truncate">{c.name}</span>
                <span className="ml-auto text-[10px] text-muted">{c.ports_in === "*" ? "n" : c.ports_in}→1</span>
              </button>
            ))}
          </div>
        ))}
      </div>
      <p className="m-0 border-t border-line p-2 text-[11px] text-muted">{t("editor.palette_hint")}</p>
    </aside>
  );
}

function propType(p: SchemaProp): { type: string; nullable: boolean; options?: unknown[] } {
  const alts = p.anyOf ?? [p];
  const nullable = alts.some((a) => a.type === "null");
  const main = alts.find((a) => a.type !== "null") ?? p;
  return { type: main.enum ? "enum" : main.type ?? "any", nullable, options: main.enum };
}

function ArgsForm({ comp, node, info, edit }: { comp?: Component; node: GNode; info?: GraphNode; edit: (fn: (d: GDoc) => GDoc) => void }) {
  const { t } = useTranslation();
  const props = comp?.args_schema.properties ?? {};
  const required = new Set(comp?.args_schema.required ?? []);
  const set = (k: string, v: unknown) => edit((d) => {
    const args = { ...node.args };
    if (v === undefined) delete args[k];
    else args[k] = v;
    return updateNode(d, node.id, { args });
  });
  if (!comp) return <p className="m-0 text-xs text-red">{t("editor.unknown_type")}</p>;
  if (!Object.keys(props).length) return <p className="m-0 text-xs text-muted">{t("editor.no_args")}</p>;
  return (
    <div className="flex flex-col gap-2.5">
      {Object.entries(props).map(([k, p]) => {
        const { type, options } = propType(p);
        const has = k in node.args;
        const v = node.args[k];
        const resolved = info?.resolved_args?.[k];
        const scaled = comp.scaled[k];
        const hint = [p.default !== undefined && !has ? `${t("editor.default")} ${JSON.stringify(p.default)}` : null,
          scaled && resolved !== undefined ? `${t(`editor.scaled_${scaled}`)} → ${JSON.stringify(resolved)}` : null].filter(Boolean).join(" · ");
        const id = `arg-${node.id}-${k}`;
        return (
          <div key={k} className="flex flex-col gap-1">
            <label htmlFor={id} className="flex items-center gap-1.5 text-xs">
              <span className={clsx("font-mono", has ? "text-text" : "text-muted")}>{k}</span>
              {required.has(k) && <span className="text-red">*</span>}
              {scaled && <Tag tone="blue">{scaled}</Tag>}
              {has && !required.has(k) && <button type="button" onClick={() => set(k, undefined)} className="ml-auto text-[11px] text-muted hover:text-text">{t("editor.reset")}</button>}
            </label>
            {type === "boolean" ? (
              <input id={id} type="checkbox" checked={Boolean(has ? v : p.default)} onChange={(e) => set(k, e.target.checked)} className="self-start" />
            ) : type === "enum" ? (
              <select id={id} value={has ? String(v) : ""} onChange={(e) => set(k, e.target.value === "" ? undefined : options?.find((o) => String(o) === e.target.value))} className={clsx(compactCls, "h-8")}>
                <option value="">{p.default !== undefined ? `(${String(p.default)})` : "—"}</option>
                {options?.map((o) => <option key={String(o)} value={String(o)}>{String(o)}</option>)}
              </select>
            ) : (
              <ValueInput id={id} value={has ? v : undefined} placeholder={p.default !== undefined ? JSON.stringify(p.default) : ""} numeric={type === "integer" || type === "number"}
                onCommit={(nv) => set(k, nv)} />
            )}
            {hint && <span className="text-[11px] text-muted">{hint}</span>}
          </div>
        );
      })}
    </div>
  );
}

/** A text box that commits a YAML value (number, list, string) on blur or Enter; empty means the default. */
function ValueInput({ id, value, placeholder, numeric, onCommit }: { id: string; value: unknown; placeholder: string; numeric: boolean; onCommit: (v: unknown) => void }) {
  const show = value === undefined ? "" : typeof value === "string" ? value : JSON.stringify(value);
  const [text, setText] = useState(show);
  const [bad, setBad] = useState(false);
  useEffect(() => setText(show), [show]);
  const commit = () => {
    if (text === show) return;
    if (text.trim() === "") { onCommit(undefined); return; }
    let v: unknown = text;
    try {
      v = JSON.parse(text);
    } catch {
      if (numeric) { setBad(true); return; }
    }
    if (numeric && typeof v !== "number") { setBad(true); return; }
    setBad(false);
    onCommit(v);
  };
  return <input id={id} value={text} placeholder={placeholder} onChange={(e) => { setText(e.target.value); setBad(false); }} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()}
    className={clsx(compactCls, "h-8 font-mono", bad && "border-red")} aria-invalid={bad} />;
}

function Inspector({ doc, node, comp, comps, info, issues, edit, onRenamed, onDelete }: {
  doc: GDoc; node: GNode; comp?: Component; comps: Component[]; info?: GraphNode; issues: string[];
  edit: (fn: (d: GDoc) => GDoc) => void; onRenamed: (id: string) => void; onDelete: () => void;
}) {
  const { t } = useTranslation();
  const [id, setId] = useState(node.id);
  const [idError, setIdError] = useState("");
  const rename = () => {
    if (id === node.id) return;
    try {
      renameNode(doc, node.id, id);
      edit((d) => renameNode(d, node.id, id));
      onRenamed(id);
      setIdError("");
    } catch (e) {
      setIdError((e as Error).message);
    }
  };
  const isOut = doc.outputs.includes(node.id);
  return (
    <div className="flex flex-col gap-4 p-3">
      <div>
        <div className="mb-1 text-[11px] font-bold tracking-wider text-muted uppercase">{t("editor.node")}</div>
        <div className="text-sm font-bold">{node.type}</div>
        {comp?.doc && <p className="mt-1 mb-0 text-xs text-muted">{comp.doc}</p>}
        <div className="num mt-1 text-xs text-accent">{shapeText(info)} {info?.params != null && <span className="text-muted">· {fmtParams(info.params)}</span>}</div>
      </div>
      {issues.length > 0 && <div role="alert" className="rounded-lg bg-red-soft px-3 py-2 text-xs text-red">{issues.map((m, k) => <div key={k}>{m}</div>)}</div>}
      <Field label={t("editor.id")} htmlFor="ins-id" hint={idError || undefined}>
        <input id="ins-id" value={id} onChange={(e) => setId(e.target.value)} onBlur={rename} onKeyDown={(e) => e.key === "Enter" && rename()} className={clsx(compactCls, "font-mono", idError && "border-red")} />
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Field label={t("editor.type")} htmlFor="ins-type">
          <select id="ins-type" value={node.type} onChange={(e) => edit((d) => updateNode(d, node.id, { type: e.target.value }))} className={clsx(compactCls, "h-8")}>
            {comps.map((c) => <option key={c.name}>{c.name}</option>)}
            {!comp && <option>{node.type}</option>}
          </select>
        </Field>
        <Field label={t("editor.group")} htmlFor="ins-group">
          <select id="ins-group" value={node.group ?? ""} onChange={(e) => edit((d) => updateNode(d, node.id, { group: e.target.value || null }))} className={clsx(compactCls, "h-8")}>
            <option value="">—</option>
            {GROUPS.map((g) => <option key={g} value={g}>{t(`group.${g}`, { defaultValue: g })}</option>)}
          </select>
        </Field>
      </div>
      <div>
        <div className="mb-1 text-xs text-muted">{t("editor.inputs")}</div>
        {!node.in.length && <p className="m-0 text-xs text-muted">{t("editor.no_inputs")}</p>}
        <ol className="m-0 flex list-none flex-col gap-1 p-0">
          {node.in.map((src, i) => (
            <li key={`${src}-${i}`} className="flex items-center gap-1 text-xs">
              <span className="num w-4 text-muted">{i}</span>
              <span className="flex-1 truncate font-mono">{src}</span>
              {info?.in_shapes?.[i] && <span className="num text-muted">{info.in_shapes[i].channels}×/{info.in_shapes[i].stride}</span>}
              <button type="button" aria-label={t("editor.move_up")} disabled={i === 0} onClick={() => edit((d) => moveInput(d, node.id, i, -1))} className="h-6 w-6 rounded text-muted hover:bg-hover disabled:opacity-30">↑</button>
              <button type="button" aria-label={t("editor.move_down")} disabled={i === node.in.length - 1} onClick={() => edit((d) => moveInput(d, node.id, i, 1))} className="h-6 w-6 rounded text-muted hover:bg-hover disabled:opacity-30">↓</button>
              <button type="button" aria-label={t("common.delete")} onClick={() => edit((d) => disconnect(d, node.id, i))} className="h-6 w-6 rounded text-muted hover:bg-hover">×</button>
            </li>
          ))}
        </ol>
      </div>
      <div>
        <div className="mb-2 text-xs text-muted">{t("editor.args")}</div>
        <ArgsForm comp={comp} node={node} info={info} edit={edit} />
      </div>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={isOut} onChange={(e) => edit((d) => ({ ...d, outputs: e.target.checked ? [...d.outputs, node.id] : d.outputs.filter((o) => o !== node.id) }))} />
        {t("editor.is_output")}
      </label>
      <Button variant="danger" onClick={onDelete}>{t("editor.delete_node")}</Button>
    </div>
  );
}

function SelectionPanel({ count, groups, onCopy, onDuplicate, onDelete, onGroup }: {
  count: number; groups: string[]; onCopy: () => void; onDuplicate: () => void; onDelete: () => void; onGroup: (g: string) => void;
}) {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="text-[11px] font-bold tracking-wider text-muted uppercase">{t("editor.n_selected", { count })}</div>
      <Field label={t("editor.group")} htmlFor="ms-group">
        <select id="ms-group" value="-" onChange={(e) => e.target.value !== "-" && onGroup(e.target.value)} className={compactCls}>
          <option value="-">{t("editor.set_group")}</option>
          {groups.map((g) => <option key={g} value={g}>{t(`group.${g}`, { defaultValue: g })}</option>)}
          <option value="">{t("group.other")}</option>
        </select>
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Button onClick={() => { onCopy(); setCopied(true); }}>{copied ? t("editor.copied") : t("editor.copy")}</Button>
        <Button onClick={onDuplicate}>{t("editor.duplicate")}</Button>
      </div>
      <Button variant="danger" onClick={onDelete}>{t("editor.delete_n", { count })}</Button>
      <p className="m-0 text-xs leading-5 text-muted">{t("editor.clipboard_hint")}</p>
    </div>
  );
}

function GraphPanel({ doc, info, edit, onPick }: { doc: GDoc; info?: GraphInfo; edit: (fn: (d: GDoc) => GDoc) => void; onPick: (id: string) => void }) {
  const { t } = useTranslation();
  const [name, setName] = useState(doc.name);
  useEffect(() => setName(doc.name), [doc.name]);
  const groups = doc.nodes.reduce<Record<string, number>>((m, n) => ({ ...m, [n.group ?? "other"]: (m[n.group ?? "other"] ?? 0) + 1 }), {});
  return (
    <div className="flex flex-col gap-4 p-3">
      <Field label={t("editor.graph_name")} htmlFor="gp-name">
        <input id="gp-name" value={name} onChange={(e) => setName(e.target.value)} onBlur={() => name.trim() && name !== doc.name && edit((d) => ({ ...d, name: name.trim() }))} className={compactCls} />
      </Field>
      <Field label={t("models.task_filter")} htmlFor="gp-task" hint={t("editor.task_hint")}>
        <select id="gp-task" value={doc.task ?? "detect"} onChange={(e) => { const task = e.target.value; edit((d) => ({ ...d, task })); }} className={compactCls}>
          {TASKS.map((k) => <option key={k} value={k}>{t(`task.${k}`)}</option>)}
        </select>
      </Field>
      <div className="flex flex-wrap gap-1.5">{Object.entries(groups).map(([g, n]) => <Tag key={g}>{t(`group.${g}`, { defaultValue: g })} {n}</Tag>)}</div>
      <div>
        <div className="mb-1 text-xs text-muted">{t("editor.outputs")}</div>
        <div className="flex flex-wrap gap-1.5">{doc.outputs.map((o) => <button key={o} type="button" onClick={() => onPick(o)} className="rounded-md bg-gold-soft px-2 py-0.5 font-mono text-xs text-gold">{o}</button>)}</div>
      </div>
      {info && info.issues.length > 0 && (
        <div>
          <div className="mb-1 text-xs text-muted">{t("editor.issues")}</div>
          <ul className="m-0 flex list-none flex-col gap-1 p-0 text-xs">
            {info.issues.map((i, k) => (
              <li key={k}>{i.node ? <button type="button" onClick={() => onPick(i.node!)} className="font-mono text-red hover:underline">{i.node}</button> : null} <span className="text-red">{i.message}</span></li>
            ))}
          </ul>
        </div>
      )}
      <p className="m-0 text-xs leading-5 whitespace-pre-line text-muted">{t("editor.help")}</p>
    </div>
  );
}

function YamlPanel({ text, onApply }: { text: string; onApply: (d: GDoc) => void }) {
  const { t } = useTranslation();
  const [value, setValue] = useState(text);
  const [error, setError] = useState("");
  const edited = useRef(false);
  useEffect(() => { if (!edited.current) setValue(text); }, [text]);
  const apply = () => {
    try {
      onApply(parseDoc(value));
      edited.current = false;
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <div className="flex h-full flex-col gap-2 p-3">
      <textarea value={value} onChange={(e) => { edited.current = true; setValue(e.target.value); }} spellCheck={false} aria-label="YAML"
        className={clsx(textareaCls, "min-h-0 flex-1 resize-none text-[11px] leading-4 whitespace-pre")} />
      {error && <div role="alert" className="text-xs text-red">{error}</div>}
      <div className="flex gap-2">
        <Button className="flex-1" onClick={() => { edited.current = false; setValue(text); setError(""); }}>{t("editor.revert")}</Button>
        <Button variant="primary" className="flex-1" onClick={apply}>{t("editor.apply")}</Button>
      </div>
    </div>
  );
}

const safeName = (s: string) => s.replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[._-]+/, "").slice(0, 80) || "model";

function SaveDialog({ open, onClose, doc, yaml, source, onSaved }: { open: boolean; onClose: () => void; doc: GDoc; yaml: string; source: string | null; onSaved: (id: string) => void }) {
  const { t } = useTranslation();
  const [name, setName] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  useEffect(() => {
    if (open) setName(source?.startsWith("user/models/") ? source.slice(12).replace(/\.yaml$/, "") : safeName(`${doc.name}_edit`));
    if (open) setOverwrite(!!source?.startsWith("user/models/"));
  }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  const qc = useQueryClient();
  const save = useMutation({
    mutationFn: () => api.saveGraph(name, yaml, overwrite),
    onSuccess: (r) => { void qc.invalidateQueries({ queryKey: ["graphs"] }); void qc.invalidateQueries({ queryKey: ["graph", r.id] }); onSaved(r.id); },
  });
  const exists = save.error && /exists/.test((save.error as Error).message);
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { save.reset(); onClose(); } }} title={t("editor.save")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
        <Field label={t("editor.file_name")} htmlFor="sv-name" hint={t("editor.save_hint", { path: `user/models/${safeName(name)}.yaml` })}>
          <input id="sv-name" value={name} onChange={(e) => setName(safeName(e.target.value))} className={inputCls} />
        </Field>
        {exists && <label className="flex items-center gap-2 text-sm text-gold"><input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />{t("editor.overwrite")}</label>}
        {save.data && (
          <p role="status" className="m-0 text-sm text-accent">{t("editor.saved_as", { id: save.data.id })}{!save.data.valid && <span className="text-gold"> {t("editor.saved_invalid")}</span>}</p>
        )}
        {save.error && !exists && <ErrorBox error={save.error} />}
        <div className="flex justify-end gap-2">
          {save.data ? <Button variant="primary" onClick={onClose}>{t("common.close")}</Button> : <Button type="submit" variant="primary" disabled={!name || save.isPending}>{t("common.save")}</Button>}
        </div>
      </form>
    </Modal>
  );
}

function TrainDialog({ open, onClose, issues, graphId, source, task, dirty, onNeedSave, onQueued }: {
  open: boolean; onClose: () => void; issues: number; graphId: string | null; source: string | null; task: string; dirty: boolean; onNeedSave: () => void; onQueued: (recipeId: string) => void;
}) {
  const { t } = useTranslation();
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: open });
  // a base recipe brings the criterion / postprocess / augmentation: only those made for the graph's task fit
  const fitting = (recipes.data ?? []).filter((r) => (r.task ?? "detect") === task);
  const hiddenOther = (recipes.data ?? []).length - fitting.length;
  const related = fitting.filter((r) => r.model === source || r.model === graphId);
  const others = fitting.filter((r) => !related.includes(r));
  const [base, setBase] = useState("");
  const [name, setName] = useState("");
  useEffect(() => {
    if (open && !base && recipes.data) setBase((related.find((r) => r.name.endsWith("_smoke")) ?? related[0] ?? others.find((r) => r.name.endsWith("_smoke")) ?? others[0])?.id ?? "");
  }, [open, recipes.data]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (graphId && base) setName(safeName(`${base.split("/").pop()!.replace(/\.yaml$/, "")}__${graphId.split("/").pop()!.replace(/\.yaml$/, "")}`));
  }, [graphId, base]);
  const qc = useQueryClient();
  const derive = useMutation({
    mutationFn: (overwrite: boolean) => api.deriveRecipe(base, graphId!, name, overwrite),
    onSuccess: async (r) => { await qc.invalidateQueries({ queryKey: ["recipes"] }); onClose(); onQueued(r.id); },
  });
  const exists = derive.error && /exists/.test((derive.error as Error).message);
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { derive.reset(); onClose(); } }} title={t("editor.train")}>
      {dirty ? (
        <div className="flex flex-col gap-4">
          <p className="m-0 text-sm text-muted">{t("editor.save_first")}</p>
          <div className="flex justify-end"><Button variant="primary" onClick={onNeedSave}>{t("editor.save")}</Button></div>
        </div>
      ) : (
        <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); derive.mutate(false); }}>
          <p className="m-0 text-[13px] text-muted">{t("editor.train_hint", { graph: graphId })}</p>
          <Field label={t("editor.base_recipe")} htmlFor="tr-base" hint={t("editor.base_hint")}>
            <select id="tr-base" value={base} onChange={(e) => setBase(e.target.value)} className={inputCls}>
              {related.length > 0 && <optgroup label={t("editor.same_model")}>{related.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</optgroup>}
              <optgroup label={t("editor.other_recipes")}>{others.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</optgroup>
            </select>
          </Field>
          {hiddenOther > 0 && <p className="m-0 text-xs text-muted">{t("editor.other_task", { task: t(`task.${task}`, { defaultValue: task }) })}</p>}
          <Field label={t("editor.recipe_name")} htmlFor="tr-name">
            <input id="tr-name" value={name} onChange={(e) => setName(safeName(e.target.value))} className={inputCls} />
          </Field>
          {exists && <p className="m-0 text-sm text-gold">{t("editor.recipe_exists")} <button type="button" className="text-accent underline" onClick={() => derive.mutate(true)}>{t("editor.overwrite")}</button></p>}
          {derive.error && !exists && <ErrorBox error={derive.error} />}
          {issues > 0 && <p role="alert" className="m-0 text-sm text-red">{t("editor.train_invalid", { count: issues })}</p>}
          <div className="flex justify-end"><Button type="submit" variant="primary" disabled={!base || !name || derive.isPending || issues > 0}>{t("editor.create_and_queue")}</Button></div>
        </form>
      )}
    </Modal>
  );
}
