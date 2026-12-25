// Pipeline editor: typed nodes on a canvas (drag, connect, zoom, pan), node parameters from their schemas,
// live validation that marks the faulty node, save / YAML import-export, and queueing a run or a sweep.
import "@xyflow/react/dist/style.css";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Background, Controls, Handle, MiniMap, Position, ReactFlow, ReactFlowProvider, useReactFlow,
  type Connection, type Edge, type Node, type NodeProps, type OnEdgesChange, type OnNodesChange,
} from "@xyflow/react";
import clsx from "clsx";
import { memo, useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";

import { Browse } from "../components/Browse";
import { Modal } from "../components/Modal";
import { SchemaFields } from "../components/SchemaForm";
import { Button, ErrorBox, Field, Loading, Tag, compactCls, inputCls, textareaCls } from "../components/ui";
import { trainJobsOf } from "../lib/actions";
import { api, parseGrid, pipelines, splitArgs } from "../lib/api";
import { commit, initHistory, redo as redoH, undo as undoH, type History } from "../lib/editor";
import {
  CATEGORIES, PORT_COLOR, addNode, autoLayout, changeType, connect, connectionError, disconnect, emptySpec, groupIssues,
  moveNodes, parseSpec, removeNodes, renameNode, setParam, splitRef, toYaml, type NodeType, type PIssue, type PSpec,
} from "../lib/pipeline";
import { useTheme } from "../lib/theme";

const NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
const CAT_COLOR: Record<string, string> = { input: "var(--blue)", model: "var(--gold)", transform: "#60a5fa", tracker: "var(--accent)", visualization: "#f472b6", output: "var(--muted)" };
const DRAG_TYPE = "application/x-cvlib-pipeline-node";

interface PData extends Record<string, unknown> { id: string; type?: NodeType; params: Record<string, unknown>; issues: PIssue[]; connected: Set<string> }

const PipeNode = memo(function PipeNode({ data, selected }: NodeProps<Node<PData>>) {
  const { t } = useTranslation();
  const ty = data.type;
  const errors = data.issues.filter((i) => i.level === "error");
  const ins = Object.entries(ty?.inputs ?? {});
  const outs = Object.entries(ty?.outputs ?? {});
  const rows = Math.max(ins.length, outs.length, 1);
  return (
    <div className={clsx("min-w-48 rounded-xl border bg-panel text-text shadow-sm", selected ? "border-accent" : errors.length ? "border-red" : "border-line2")}
      data-testid={`pnode-${data.id}`}>
      <div className="flex items-center gap-2 rounded-t-xl border-b border-line px-3 py-2" style={{ boxShadow: `inset 3px 0 0 ${CAT_COLOR[ty?.category ?? ""] ?? "var(--red)"}` }}>
        <div className="min-w-0">
          <div className="truncate text-[13px] font-bold">{ty ? t(`pnode.${ty.type}`, { defaultValue: ty.label }) : "?"}</div>
          <div className="truncate font-mono text-[11px] text-muted">{data.id}</div>
        </div>
        {errors.length > 0 && <span className="ml-auto rounded bg-red-soft px-1.5 text-[11px] text-red" title={errors.map((e) => e.message).join("\n")}>{errors.length}</span>}
        {!errors.length && data.issues.length > 0 && <span className="ml-auto rounded bg-gold-soft px-1.5 text-[11px] text-gold" title={data.issues.map((e) => e.message).join("\n")}>!</span>}
      </div>
      <div className="flex flex-col py-1.5">
        {Array.from({ length: rows }, (_, i) => {
          const inp = ins[i], out = outs[i];
          return (
            <div key={i} className="relative flex h-[22px] items-center justify-between gap-6 px-3 text-[11px]">
              {inp ? (
                <span className="flex items-center gap-1.5">
                  <Handle type="target" id={`in:${inp[0]}`} position={Position.Left} style={{ background: PORT_COLOR[inp[1].type] ?? "var(--muted)", width: 10, height: 10 }} />
                  <span className={clsx(inp[1].required && !data.connected.has(inp[0]) ? "text-red" : "text-muted")}>{inp[0]}</span>
                  <span className="text-[10px] opacity-60">{inp[1].type}</span>
                </span>
              ) : <span />}
              {out ? (
                <span className="flex items-center gap-1.5">
                  <span className="text-[10px] opacity-60">{out[1]}</span><span className="text-muted">{out[0]}</span>
                  <Handle type="source" id={`out:${out[0]}`} position={Position.Right} style={{ background: PORT_COLOR[out[1]] ?? "var(--muted)", width: 10, height: 10 }} />
                </span>
              ) : <span />}
            </div>
          );
        })}
      </div>
    </div>
  );
});
const NODE_TYPES = { pipe: PipeNode };

export function PipelineEditor() {
  return <ReactFlowProvider><Inner /></ReactFlowProvider>;
}

function Inner() {
  const { t } = useTranslation();
  const routeName = decodeURIComponent(useParams().name ?? "new");
  const [query] = useSearchParams();
  const tplName = query.get("template");
  const isNew = routeName === "new";
  const navigate = useNavigate();
  const qc = useQueryClient();
  const theme = useTheme((s) => s.theme);
  const rf = useReactFlow();

  const catalog = useQuery({ queryKey: ["pipeline-nodes"], queryFn: pipelines.nodes, staleTime: Infinity });
  const types = useMemo(() => new Map((catalog.data?.nodes ?? []).map((n) => [n.type, n])), [catalog.data]);
  const accepts = useMemo(() => catalog.data?.accepts ?? {}, [catalog.data]);
  const loaded = useQuery({ queryKey: ["pipeline", routeName], queryFn: () => pipelines.get(routeName), enabled: !isNew, staleTime: Infinity, retry: false });
  const tpl = useQuery({ queryKey: ["pipeline-template", tplName], queryFn: () => pipelines.fromTemplate(tplName!), enabled: isNew && !!tplName, staleTime: Infinity });

  const [hist, setHist] = useState<History<PSpec> | null>(null);
  const [modified, setModified] = useState<number | null>(null);
  const [dirty, setDirty] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const [yamlOpen, setYamlOpen] = useState(false);
  const [dialog, setDialog] = useState<"save" | "run" | null>(null);
  const [drag, setDrag] = useState<Record<string, { x: number; y: number }>>({});
  const [deep, setDeep] = useState<{ issues: PIssue[]; valid: boolean; at: string } | null>(null);
  const spec = hist?.present ?? null;

  useEffect(() => {
    if (hist) return;
    if (isNew && !tplName) { setHist(initHistory(emptySpec("pipeline"))); return; }
    const src = isNew ? tpl.data?.spec : loaded.data?.spec;
    if (src) { setHist(initHistory(autoLayout(src))); setModified(loaded.data?.modified ?? null); }
  }, [hist, isNew, tplName, tpl.data, loaded.data]);

  const edit = useCallback((fn: (s: PSpec) => PSpec) => {
    setHist((h) => {
      if (!h) return h;
      let next: PSpec;
      try {
        next = fn(h.present);
      } catch (e) {
        window.alert((e as Error).message);
        return h;
      }
      if (next === h.present) return h;
      setDirty(true);
      return commit(h, next);
    });
  }, []);
  const step = useCallback((fn: typeof undoH) => setHist((h) => {
    const next = h && fn(h);
    if (next !== h) setDirty(true);
    return next;
  }), []);
  const undo = useCallback(() => step(undoH), [step]);
  const redo = useCallback(() => step(redoH), [step]);

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // ------------------------------------------------------------------ validation (live: structure; on demand: files and models)
  const yamlText = useMemo(() => (spec ? toYaml(spec) : ""), [spec]);
  const [checked, setChecked] = useState<PSpec | null>(null);
  useEffect(() => {
    const h = window.setTimeout(() => setChecked(spec), 350);
    return () => window.clearTimeout(h);
  }, [spec]);
  const check = useQuery({ queryKey: ["pipeline-check", checked && toYaml(checked)], queryFn: () => pipelines.validate(checked!, false), enabled: !!checked, placeholderData: (p) => p });
  const deepCurrent = deep && deep.at === yamlText ? deep : null;
  const issues = deepCurrent?.issues ?? check.data?.issues ?? [];
  const { byNode, global } = useMemo(() => groupIssues(issues, spec ?? emptySpec()), [issues, spec]);
  const nErrors = issues.filter((i) => i.level === "error").length;
  const runDeep = useMutation({ // the result belongs to the spec that was sent, not to edits made meanwhile
    mutationFn: (s: PSpec) => pipelines.validate(s, true), onSuccess: (r, s) => setDeep({ ...r, at: toYaml(s) }),
  });

  // ------------------------------------------------------------------ canvas
  const pos = useCallback((id: string) => drag[id] ?? { x: spec?.nodes[id]?.position?.[0] ?? 0, y: spec?.nodes[id]?.position?.[1] ?? 0 }, [spec, drag]);
  const nodes = useMemo<Node<PData>[]>(() => Object.entries(spec?.nodes ?? {}).map(([id, n]) => ({
    id, type: "pipe", position: pos(id), selected: id === sel,
    data: { id, type: types.get(n.type), params: n.params ?? {}, issues: byNode.get(id) ?? [], connected: new Set(Object.keys(n.inputs ?? {})) },
  })), [spec, pos, sel, types, byNode]);
  const edges = useMemo<Edge[]>(() => Object.entries(spec?.nodes ?? {}).flatMap(([dst, n]) => Object.entries(n.inputs ?? {}).map(([port, ref]) => {
    const [src, out] = splitRef(ref);
    const vt = types.get(spec?.nodes[src]?.type ?? "")?.outputs[out];
    return { id: `${dst}:${port}`, source: src, sourceHandle: `out:${out}`, target: dst, targetHandle: `in:${port}`, style: { stroke: PORT_COLOR[vt ?? ""] ?? "var(--red)", strokeWidth: 2 } };
  })), [spec, types]);

  const dragRef = useRef<Record<string, { x: number; y: number }>>({});
  const onNodesChange = useCallback<OnNodesChange<Node<PData>>>((changes) => {
    const moves: Record<string, { x: number; y: number }> = {};
    let done = false;
    const removed: string[] = [];
    for (const c of changes) {
      if (c.type === "position" && c.position) moves[c.id] = c.position;
      if (c.type === "position" && !c.dragging) done = true;
      if (c.type === "remove") removed.push(c.id);
      if (c.type === "select" && c.selected) setSel(c.id);
    }
    if (Object.keys(moves).length) { dragRef.current = { ...dragRef.current, ...moves }; setDrag(dragRef.current); }
    if (done) {
      const final = dragRef.current;
      dragRef.current = {};
      setDrag({});
      if (Object.keys(final).length) edit((s) => moveNodes(s, Object.fromEntries(Object.entries(final).map(([k, p]) => [k, [p.x, p.y]]))));
    }
    if (removed.length) { edit((s) => removeNodes(s, removed)); setSel(null); }
  }, [edit]);
  const onEdgesChange = useCallback<OnEdgesChange>((changes) => {
    const cut = changes.getByType("remove").map((c) => c.id.split(":") as [string, string]);
    if (cut.length) edit((s) => cut.reduce((acc, [dst, port]) => disconnect(acc, dst, port), s));
  }, [edit]);
  const why = useCallback((c: Connection | Edge) => {
    if (!spec || !c.source || !c.target) return "incomplete";
    return connectionError(spec, types, accepts, c.source, (c.sourceHandle ?? "").replace(/^out:/, ""), c.target, (c.targetHandle ?? "").replace(/^in:/, ""));
  }, [spec, types, accepts]);
  const onConnect = useCallback((c: Connection) => {
    if (why(c)) return;
    edit((s) => connect(s, c.source, (c.sourceHandle ?? "").replace(/^out:/, ""), c.target, (c.targetHandle ?? "").replace(/^in:/, ""),
      types.get(s.nodes[c.target]?.type ?? "")?.exclusive_inputs));
  }, [edit, why, types]);

  const add = useCallback((type: string, screen?: { x: number; y: number }) => {
    const ty = types.get(type);
    if (!ty) return;
    const r = document.querySelector(".react-flow")?.getBoundingClientRect();
    const at = rf.screenToFlowPosition(screen ?? { x: (r?.left ?? 0) + (r?.width ?? 800) / 2, y: (r?.top ?? 0) + (r?.height ?? 600) / 2 });
    let id = "";
    edit((s) => {
      const [next, nid] = addNode(s, ty, [at.x, at.y]);
      id = nid;
      // wire the new node to the selected one when the ports fit, the usual way chains are built
      if (sel && next.nodes[sel]) {
        const from = types.get(next.nodes[sel].type);
        for (const [out] of Object.entries(from?.outputs ?? {})) for (const port of Object.keys(ty.inputs)) {
          if (!connectionError(next, types, accepts, sel, out, nid, port) && !next.nodes[nid].inputs?.[port]) return connect(next, sel, out, nid, port);
        }
      }
      return next;
    });
    window.setTimeout(() => setSel(id), 0);
  }, [types, accepts, rf, edit, sel]);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    const type = e.dataTransfer.getData(DRAG_TYPE);
    if (type) add(type, { x: e.clientX, y: e.clientY });
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); (document.activeElement as HTMLElement | null)?.blur(); setDialog("save"); return; }
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); if (e.shiftKey) redo(); else undo(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undo, redo]);

  const save = useMutation({
    mutationFn: (name: string) => pipelines.save(name, { spec: { ...spec!, name }, modified: name === routeName ? modified : null, overwrite: name === routeName }),
    onSuccess: (r) => {
      setModified(r.modified);
      setDirty(false);
      setHist((h) => (h ? { ...h, present: { ...h.present, name: r.name } } : h));
      void qc.invalidateQueries({ queryKey: ["pipelines"] });
      qc.setQueryData(["pipeline", r.name], { name: r.name, yaml: toYaml(r.spec), spec: r.spec, modified: r.modified, issues: r.issues });
      if (r.name !== routeName) navigate(`/pipelines/edit/${encodeURIComponent(r.name)}`, { replace: true });
      setDialog(null);
    },
  });

  const loadError = loaded.error ?? tpl.error ?? catalog.error;
  if (loadError) return <div className="p-6"><ErrorBox error={loadError} /></div>;
  if (!hist && !isNew && loaded.data && !loaded.data.spec) {
    // a saved file that no longer reads as a pipeline (edited by hand): show why, and let the YAML be fixed here
    return (
      <div className="flex h-full flex-col gap-3 p-6">
        <h1 className="m-0 text-lg">{routeName}</h1>
        <ul role="alert" className="m-0 list-none space-y-1 p-0 text-sm text-red">
          {loaded.data.issues.map((i, k) => <li key={k}>{i.message}</li>)}
        </ul>
        <div className="min-h-0 flex-1 rounded border border-line">
          <YamlPanel text={loaded.data.yaml} onApply={(s) => { setHist(initHistory(autoLayout(s))); setModified(loaded.data?.modified ?? null); }} />
        </div>
      </div>
    );
  }
  if (!spec || !catalog.data) return <div className="p-6"><Loading /></div>;
  const selNode = sel ? spec.nodes[sel] : undefined;

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <Link to="/pipelines" className="shrink-0 text-sm no-underline">← {t("pipe.title")}</Link>
        <span className="truncate text-sm font-bold" data-testid="pipeline-name">{isNew ? t("pipe.unsaved") : routeName}{dirty ? " •" : ""}</span>
        <div className="flex-1" />
        <span className={clsx("text-xs", nErrors ? "text-red" : "text-accent")} role="status" data-testid="pipeline-status">
          {nErrors ? t("pipe.n_errors", { count: nErrors }) : deepCurrent?.valid ? t("pipe.checked") : t("pipe.valid")}
        </span>
        <button type="button" onClick={undo} disabled={!hist?.past.length} title="Ctrl Z" className={clsx(compactCls, "disabled:opacity-40")}>{t("annotate.undo")}</button>
        <button type="button" onClick={redo} disabled={!hist?.future.length} title="Ctrl Shift Z" className={clsx(compactCls, "disabled:opacity-40")}>{t("annotate.redo")}</button>
        <button type="button" onClick={() => edit((s) => autoLayout({ ...s, nodes: Object.fromEntries(Object.entries(s.nodes).map(([k, n]) => [k, { ...n, position: undefined }])) }))} className={compactCls}>{t("editor.auto_layout")}</button>
        <button type="button" onClick={() => setYamlOpen((v) => !v)} aria-pressed={yamlOpen} className={clsx(compactCls, yamlOpen && "border-accent text-accent")}>YAML</button>
        <button type="button" onClick={() => runDeep.mutate(spec)} disabled={runDeep.isPending} className={compactCls} title={t("pipe.check_hint")}>{runDeep.isPending ? t("pipe.checking") : t("pipe.check")}</button>
        <button type="button" onClick={() => setDialog("save")} className={compactCls}>{t("editor.save")}</button>
        <button type="button" onClick={() => setDialog("run")} className="h-9 rounded-lg bg-accent px-3 text-sm font-bold text-accent-ink hover:bg-accent-hi">{t("pipe.run")}</button>
      </header>
      <div className="flex min-h-0 flex-1">
        <Palette types={catalog.data.nodes} onAdd={(ty) => add(ty)} />
        <div className="relative min-w-0 flex-1" onDrop={onDrop} onDragOver={(e) => e.preventDefault()}>
          <ReactFlow nodes={nodes} edges={edges} nodeTypes={NODE_TYPES} forceColorMode={theme}
            onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} onConnect={onConnect} isValidConnection={(c) => !why(c)}
            onPaneClick={() => setSel(null)} deleteKeyCode={["Delete", "Backspace"]} fitView minZoom={0.2} proOptions={{ hideAttribution: true }}>
            <Background gap={24} size={1} />
            <Controls showInteractive={false} />
            <MiniMap pannable zoomable nodeColor={(n) => CAT_COLOR[(n.data as PData).type?.category ?? ""] ?? "var(--red)"} style={{ background: "var(--inner)" }} />
          </ReactFlow>
          {global.length > 0 && (
            <div role="alert" className="absolute top-2 left-2 max-w-[60%] rounded-lg bg-red-soft px-3 py-2 text-xs text-red">{global.map((i, k) => <div key={k}>{i.message}</div>)}</div>
          )}
          {!Object.keys(spec.nodes).length && <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-muted">{t("pipe.empty_hint")}</div>}
        </div>
        <aside className="flex w-80 shrink-0 flex-col overflow-y-auto border-l border-line bg-panel">
          {yamlOpen ? <YamlPanel text={yamlText} onApply={(s) => edit(() => autoLayout(s))} /> : selNode && sel ? (
            <Inspector key={sel} id={sel} spec={spec} types={types} issues={byNode.get(sel) ?? []} edit={edit}
              onRenamed={setSel} onDelete={() => { edit((s) => removeNodes(s, [sel])); setSel(null); }} />
          ) : <Overview spec={spec} edit={edit} issues={issues} onPick={setSel} />}
        </aside>
      </div>
      <SaveDialog open={dialog === "save"} onClose={() => setDialog(null)} initial={isNew ? "" : routeName} pending={save.isPending} error={save.error}
        onSave={(n) => save.mutate(n)} />
      <RunDialog open={dialog === "run"} onClose={() => setDialog(null)} spec={spec} name={isNew ? null : routeName} dirty={dirty} errors={nErrors}
        onQueued={(jobId) => navigate(`/tracking/${jobId}`)} />
    </div>
  );
}

function Palette({ types, onAdd }: { types: NodeType[]; onAdd: (type: string) => void }) {
  const { t } = useTranslation();
  return (
    <aside className="flex w-52 shrink-0 flex-col overflow-y-auto border-r border-line bg-panel p-2" aria-label={t("pipe.nodes")}>
      {CATEGORIES.map((cat) => (
        <div key={cat} className="mb-2">
          <div className="px-1 py-1 text-[11px] font-bold tracking-wider text-muted uppercase">{t(`pcat.${cat}`, { defaultValue: cat })}</div>
          {types.filter((n) => n.category === cat).map((n) => (
            <button key={n.type} type="button" draggable onDragStart={(e) => e.dataTransfer.setData(DRAG_TYPE, n.type)} onClick={() => onAdd(n.type)}
              title={n.description} className="flex h-8 w-full items-center gap-2 rounded-md px-2 text-left text-[13px] hover:bg-hover">
              <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: CAT_COLOR[cat] }} />
              <span className="truncate">{t(`pnode.${n.type}`, { defaultValue: n.label })}</span>
            </button>
          ))}
        </div>
      ))}
      <p className="m-0 mt-auto border-t border-line p-2 text-[11px] text-muted">{t("pipe.palette_hint")}</p>
    </aside>
  );
}

function Inspector({ id, spec, types, issues, edit, onRenamed, onDelete }: {
  id: string; spec: PSpec; types: Map<string, NodeType>; issues: PIssue[]; edit: (fn: (s: PSpec) => PSpec) => void; onRenamed: (id: string) => void; onDelete: () => void;
}) {
  const { t } = useTranslation();
  const node = spec.nodes[id];
  const ty = types.get(node.type);
  const [name, setName] = useState(id);
  const [nameErr, setNameErr] = useState("");
  const published = useQuery({ queryKey: ["leaderboard"], queryFn: api.leaderboard, enabled: types.get(node?.type)?.category === "model" }).data ?? [];
  const siblings = [...types.values()].filter((n) => n.category === ty?.category
    && (n.category !== "tracker" || Object.keys(n.inputs).join() === Object.keys(ty.inputs).join())); // a tracker of keypoints cannot take detections
  const fieldErrors: Record<string, string[]> = {};
  for (const i of issues) if (i.field) (fieldErrors[i.field] ??= []).push(i.message);
  const rename = () => {
    if (name === id) return;
    try {
      renameNode(spec, id, name);
      edit((s) => renameNode(s, id, name));
      onRenamed(name);
      setNameErr("");
    } catch (e) {
      setNameErr((e as Error).message);
    }
  };
  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="flex items-center gap-2">
        <Tag tone="muted">{t(`pcat.${ty?.category ?? "unknown"}`, { defaultValue: ty?.category ?? "?" })}</Tag>
        <button type="button" onClick={onDelete} className="ml-auto text-xs text-red">{t("pipe.delete")}</button>
      </div>
      {ty && <p className="m-0 text-xs text-muted">{ty.description}</p>}
      <Field label={t("pipe.node_id")} htmlFor="pn-id" hint={nameErr || undefined}>
        <input id="pn-id" value={name} onChange={(e) => setName(e.target.value)} onBlur={rename} onKeyDown={(e) => e.key === "Enter" && rename()} className={clsx(compactCls, "w-full font-mono", nameErr && "border-red")} />
      </Field>
      {siblings.length > 1 && (
        <Field label={t("pipe.node_type")} htmlFor="pn-type">
          <select id="pn-type" value={node.type} onChange={(e) => edit((s) => changeType(s, id, types.get(e.target.value)!))} className={clsx(compactCls, "w-full")}>
            {siblings.map((n) => <option key={n.type} value={n.type}>{t(`pnode.${n.type}`, { defaultValue: n.label })}</option>)}
          </select>
        </Field>
      )}
      {issues.filter((i) => !i.field).map((i, k) => (
        <p key={k} role="alert" className={clsx("m-0 rounded-md px-2 py-1.5 text-xs", i.level === "error" ? "bg-red-soft text-red" : "bg-gold-soft text-gold")}>{i.message}</p>
      ))}
      {ty && Object.keys(ty.schema.properties ?? {}).length > 0 && (
        <SchemaFields schema={ty.schema} values={node.params ?? {}} idPrefix={`pn-${id}`} errors={fieldErrors}
          onChange={(k, v) => edit((s) => setParam(s, id, k, v))}
          custom={(k, fid) => (hasPicker(ty.category, k)
            ? <ParamPicker field={k} id={fid} node={node.type} category={ty.category} value={node.params?.[k]} onChange={(v) => edit((s) => {
              const next = setParam(s, id, k, v);
              // the published weights go with their recipe; a file of one's own stays
              if (k !== "recipe" || (node.params?.weights && !published.some((r) => r.weights === node.params?.weights))) return next;
              return setParam(next, id, "weights", published.find((r) => r.recipe_id === v)?.weights || undefined);
            })} />
            : null)} />
      )}
    </div>
  );
}

const hasPicker = (category: string, field: string) =>
  (category === "model" && ["recipe", "job", "weights"].includes(field)) || (category === "input" && ["path", "job"].includes(field)) || field === "ground_truth";

/** Pickers for the parameters that name things the server knows: recipes, weights, training jobs, files. */
function ParamPicker({ field, id, node, category, value, onChange }: { field: string; id: string; node: string; category: string; value: unknown; onChange: (v: unknown) => void }) {
  const { t } = useTranslation();
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: category === "model" && (field === "recipe" || field === "job") });
  const weights = useQuery({ queryKey: ["weights"], queryFn: api.weights, enabled: category === "model" && field === "weights" });
  const jobs = useQuery({ queryKey: ["jobs", "train-done"], queryFn: () => api.jobs({ status: ["done"], limit: 200 }), enabled: category === "model" && field === "job" });
  const poses = useQuery({ queryKey: ["pose-jobs"], queryFn: pipelines.poseJobs, enabled: node === "pose_input" && field === "job" });
  const upload = useMutation({ mutationFn: (f: File) => api.upload(f, f.name), onSuccess: (r) => onChange(r.path) });
  const file = useRef<HTMLInputElement>(null);
  const task = ({ instance_seg_model: "instance_seg", classification_model: "classify", segmentation_model: "semantic_seg", keypoint_model: "keypoint", action_model: "action" } as Record<string, string>)[node] ?? "detect";
  if (category === "model" && field === "recipe") {
    const list = (recipes.data ?? []).filter((r) => (r.task ?? "detect") === task);
    return (
      <select id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value || undefined)} className={clsx(compactCls, "h-8")}>
        <option value="">—</option>
        {value != null && value !== "" && !list.some((r) => r.id === value) && <option value={String(value)}>{String(value)}</option>}
        {list.map((r) => <option key={r.id} value={r.id}>{r.id}</option>)}
      </select>
    );
  }
  if (category === "input" && field === "job") { // finished runs with keypoints of tracks
    const list = [...new Map((poses.data ?? []).map((j) => [j.id, j])).values()];
    return (
      <select id={id} value={value == null ? "" : String(value)} onChange={(e) => onChange(e.target.value ? Number(e.target.value) : undefined)} className={clsx(compactCls, "h-8")}>
        <option value="">—</option>
        {value != null && value !== "" && !list.some((j) => j.id === Number(value)) && <option value={String(value)}>#{String(value)}</option>}
        {list.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}
      </select>
    );
  }
  if (category === "model" && field === "job") {
    const list = trainJobsOf(jobs.data?.jobs, recipes.data, task);
    return (
      <select id={id} value={value == null ? "" : String(value)} onChange={(e) => onChange(e.target.value ? Number(e.target.value) : undefined)} className={clsx(compactCls, "h-8")}>
        <option value="">—</option>
        {value != null && value !== "" && !list.some((j) => j.id === Number(value)) && <option value={String(value)}>#{String(value)}</option>}
        {list.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.name}</option>)}
      </select>
    );
  }
  if (category === "model" && field === "weights") {
    return (
      <>
        <div className="flex gap-1.5">
          <input id={id} list={`${id}-list`} value={String(value ?? "")} onChange={(e) => onChange(e.target.value || undefined)} placeholder={t("pipe.weights_hint")} className={clsx(compactCls, "h-8 min-w-0 flex-1 font-mono")} />
          <Browse kind="weights" onPick={onChange} className="h-8" />
        </div>
        <datalist id={`${id}-list`}>{(weights.data ?? []).map((w) => <option key={w.name} value={w.name} />)}</datalist>
      </>
    );
  }
  if ((category === "input" && field === "path") || field === "ground_truth") {
    return (
      <div className="flex flex-wrap gap-1.5">
        <input id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value || undefined)} placeholder={t("pipe.path_hint")} className={clsx(compactCls, "h-8 min-w-0 flex-1 basis-full font-mono")} />
        <Browse kind={field === "ground_truth" || node === "pose_input" ? "any" : node === "video_input" ? "video" : "image"} orFolder={field === "path"} value={String(value ?? "")} onPick={onChange} className="h-8" />
        {field === "path" && node !== "pose_input" && (
          <>
            <input ref={file} type="file" className="hidden" accept={node === "video_input" ? "video/*" : "image/*"} aria-label={t("pipe.upload")}
              onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) upload.mutate(f); }} />
            <button type="button" onClick={() => file.current?.click()} disabled={upload.isPending} className={clsx(compactCls, "h-8 shrink-0")}>{upload.isPending ? "…" : t("pipe.upload")}</button>
          </>
        )}
      </div>
    );
  }
  return null;
}

function Overview({ spec, edit, issues, onPick }: { spec: PSpec; edit: (fn: (s: PSpec) => PSpec) => void; issues: PIssue[]; onPick: (id: string) => void }) {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col gap-3 p-3">
      <Field label={t("pipe.description")} htmlFor="p-desc">
        <textarea id="p-desc" defaultValue={spec.description ?? ""} onBlur={(e) => edit((s) => (e.target.value === (s.description ?? "") ? s : { ...s, description: e.target.value || undefined }))} className={textareaCls} />
      </Field>
      <div className="text-xs font-bold tracking-wider text-muted uppercase">{t("pipe.issues")}</div>
      {!issues.length ? <p className="m-0 text-xs text-accent">{t("pipe.no_issues")}</p> : (
        <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
          {issues.map((i, k) => (
            <li key={k}>
              <button type="button" disabled={!i.node || !(i.node in spec.nodes)} onClick={() => i.node && onPick(i.node)}
                className={clsx("w-full rounded-md px-2 py-1.5 text-left text-xs", i.level === "error" ? "bg-red-soft text-red" : "bg-gold-soft text-gold")}>
                {i.node && <code className="mr-1">[{i.node}{i.field ? `.${i.field}` : ""}]</code>}{i.message}
              </button>
            </li>
          ))}
        </ul>
      )}
      <p className="m-0 text-[11px] text-muted">{t("pipe.overview_hint")}</p>
    </div>
  );
}

function YamlPanel({ text, onApply }: { text: string; onApply: (s: PSpec) => void }) {
  const { t } = useTranslation();
  const [value, setValue] = useState(text);
  const [err, setErr] = useState("");
  useEffect(() => setValue(text), [text]);
  return (
    <div className="flex h-full flex-col gap-2 p-3">
      <textarea aria-label="YAML" value={value} onChange={(e) => setValue(e.target.value)} spellCheck={false} className={clsx(textareaCls, "min-h-0 flex-1")} />
      {err && <p role="alert" className="m-0 text-xs text-red">{err}</p>}
      <Button onClick={() => { try { onApply(parseSpec(value)); setErr(""); } catch (e) { setErr((e as Error).message); } }} disabled={value === text}>{t("editor.apply")}</Button>
    </div>
  );
}

function SaveDialog({ open, onClose, initial, pending, error, onSave }: { open: boolean; onClose: () => void; initial: string; pending: boolean; error: unknown; onSave: (name: string) => void }) {
  const { t } = useTranslation();
  const [name, setName] = useState(initial);
  useEffect(() => { if (open) setName(initial); }, [open, initial]);
  return (
    <Modal open={open} onOpenChange={(o) => !o && onClose()} title={t("editor.save")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (NAME.test(name)) onSave(name); }}>
        <Field label={t("pipe.name")} htmlFor="ps-name" hint={t("pipe.name_hint")}>
          <input id="ps-name" autoFocus value={name} onChange={(e) => setName(e.target.value)} className={inputCls} />
        </Field>
        {error != null && <ErrorBox error={error} />}
        <div className="flex justify-end gap-2"><Button type="button" onClick={onClose}>{t("common.cancel")}</Button><Button type="submit" variant="primary" disabled={!NAME.test(name) || pending}>{t("editor.save")}</Button></div>
      </form>
    </Modal>
  );
}

function RunDialog({ open, onClose, spec, name, dirty, errors, onQueued }: {
  open: boolean; onClose: () => void; spec: PSpec; name: string | null; dirty: boolean; errors: number; onQueued: (jobId: number) => void;
}) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [jobName, setJobName] = useState("");
  const [priority, setPriority] = useState("");
  const [overrides, setOverrides] = useState("");
  const [grid, setGrid] = useState("");
  const [gridErr, setGridErr] = useState("");
  const run = useMutation({
    mutationFn: () => {
      let g: Record<string, unknown[]> | null = null;
      if (grid.trim()) g = parseGrid(grid);
      // a saved, unchanged pipeline is queued by name; anything else as it is on screen
      return pipelines.run({ ...(name && !dirty ? { name } : { spec, ...(name ? { name } : {}) }), job_name: jobName || undefined,
        priority: priority === "" ? null : Number(priority), overrides: splitArgs(overrides), grid: g });
    },
    onSuccess: (r) => { void qc.invalidateQueries({ queryKey: ["jobs"] }); onClose(); onQueued(r.jobs[0].id); },
    onError: (e) => setGridErr(e instanceof Error && !("status" in e) ? e.message : ""),
  });
  return (
    <Modal open={open} onOpenChange={(o) => { if (!o) { run.reset(); onClose(); } }} title={t("pipe.run")}>
      <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        {errors > 0 && <p role="alert" className="m-0 rounded-md bg-red-soft px-3 py-2 text-sm text-red">{t("pipe.run_errors", { count: errors })}</p>}
        {dirty && name && <p className="m-0 text-xs text-muted">{t("pipe.run_unsaved")}</p>}
        <Field label={t("pipe.job_name")} htmlFor="pr-name"><input id="pr-name" value={jobName} onChange={(e) => setJobName(e.target.value)} placeholder={name ?? spec.name} className={inputCls} /></Field>
        <Field label={t("exp.priority")} htmlFor="pr-prio"><input id="pr-prio" type="number" value={priority} onChange={(e) => setPriority(e.target.value)} className={inputCls} /></Field>
        <Field label={t("pipe.overrides")} htmlFor="pr-over" hint={t("pipe.overrides_hint")}><input id="pr-over" value={overrides} onChange={(e) => setOverrides(e.target.value)} className={clsx(inputCls, "font-mono")} /></Field>
        <Field label={t("pipe.sweep_grid")} htmlFor="pr-grid" hint={t("pipe.sweep_hint")}>
          <textarea id="pr-grid" value={grid} onChange={(e) => setGrid(e.target.value)} placeholder={"nodes.tracker.type=sort,bytetrack\nnodes.tracker.params.track_thresh=0.4,0.6"} className={textareaCls} />
        </Field>
        {gridErr && <p role="alert" className="m-0 text-xs text-red">{gridErr}</p>}
        {run.error != null && !gridErr && <ErrorBox error={run.error} />}
        <div className="flex justify-end gap-2"><Button type="button" onClick={onClose}>{t("common.cancel")}</Button><Button type="submit" variant="primary" disabled={run.isPending}>{t("pipe.queue")}</Button></div>
      </form>
    </Modal>
  );
}
