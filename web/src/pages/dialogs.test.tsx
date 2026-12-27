import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { AppRoutes } from "../App";
import contract from "../contract.json";

type Answer = { status?: number; body: unknown } | Promise<{ status?: number; body: unknown }>;
let routes: Record<string, (body: unknown) => Answer>; // "METHOD /path" -> answer; anything else is []

beforeEach(() => {
  setLang("en");
  routes = { "GET /api/annotate/options": () => ({ body: contract.project_options }) };
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
    const r = await (routes[`${init?.method ?? "GET"} ${url.split("?")[0]}`]?.(body) ?? { body: [] });
    return new Response(JSON.stringify(r.body), { status: r.status ?? 200, headers: { "content-type": "application/json" } });
  }));
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});

function open(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
}
const recipe = (name: string, task: string, more = {}) => ({ id: `builtin/recipes/${name}.yaml`, name, task, ...more });
const dialog = async () => within(await screen.findByRole("dialog"));

describe("choosing a file", () => {
  const list = (path: string, folders: string[], files: string[]) => ({ path, parent: path === "/" ? null : "/", separator: "/", folders, files, more: false, places: [{ name: "home", path: "/home/me" }, { name: "/", path: "/" }] });

  it("shows the folders of the server, or the window of the desktop in the app", async () => {
    const asked: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const u = new URL(url, "http://x");
      if (u.pathname === "/api/files") { asked.push(`${u.searchParams.get("kind")} ${u.searchParams.get("path")}`); return new Response(JSON.stringify(u.searchParams.get("path") === "/home/me/code" ? list("/home/me/code", [], ["net.py"]) : list("/home/me", ["code"], [])), { headers: { "content-type": "application/json" } }); }
      return new Response(u.pathname === "/api/modules" ? JSON.stringify({ enabled: true, sources: [] }) : "[]", { headers: { "content-type": "application/json" } });
    }));
    open("/components");
    fireEvent.click(await screen.findByRole("button", { name: "Add a Python file or folder" }));
    fireEvent.click(screen.getByRole("button", { name: "Browse…" }));
    const d = await dialog();
    fireEvent.click(await d.findByRole("button", { name: /code/ }));
    fireEvent.click(await d.findByRole("button", { name: /net\.py/ }));
    expect((screen.getByLabelText("Python file or folder") as HTMLInputElement).value).toBe("/home/me/code/net.py");
    expect(asked).toEqual(["python ", "python /home/me/code"]);

    const pick = vi.fn(async (kind: string) => (kind === "folder" ? ["/picked"] : []));
    vi.stubGlobal("pywebview", { api: { pick } });
    vi.stubGlobal("__cvlibApp", { local: true, home: () => {} });
    fireEvent.change(screen.getByLabelText("Python file or folder"), { target: { value: "x" } });
    fireEvent.click(screen.getByRole("button", { name: "File…" }));
    fireEvent.click(screen.getByRole("button", { name: "Folder…" }));
    await waitFor(() => expect((screen.getByLabelText("Python file or folder") as HTMLInputElement).value).toBe("/picked"));
    expect(pick.mock.calls.map((c) => c[0])).toEqual(["python", "folder"]);
    vi.unstubAllGlobals();
    localStorage.removeItem("cvlib.folder");
  });
});

describe("own modules", () => {
  const gate = { name: "blocks.Gate", category: "own", ports_in: 1, ports_out: null, uses_targets: false, doc: "", args_schema: { properties: { dim: { default: null } } }, scaled: {}, source: "blocks", line: 3, auto: "dim", unusable: "" };
  const source = { name: "blocks", path: "/x/blocks.py", stamp: "1", components: [gate, { ...gate, name: "blocks.Odd", unusable: "needs a module" }], problems: [{ message: "SyntaxError: oops", file: "/x/bad.py", line: 7, component: "" }] };

  it("adds a file in the editor and puts its component on the canvas", async () => {
    let sources: unknown[] = [];
    const sent: string[] = [];
    routes["GET /api/modules"] = () => ({ body: { enabled: true, sources } });
    routes["POST /api/modules"] = (b) => { sent.push((b as { path: string }).path); if (sent.length === 1) return { status: 422, body: { detail: "nope" } }; sources = [source]; return { status: 201, body: source }; };
    routes["POST /api/graph/validate"] = () => ({ body: { name: "g", task: "detect", valid: true, issues: [], nodes: [], outputs: [], scales: {}, scale: null, layout: {} } });
    open("/editor");
    const panel = within(await screen.findByRole("region", { name: "My modules" }));
    fireEvent.click(panel.getByRole("button", { name: "Add a Python file or folder" }));
    fireEvent.change(panel.getByRole("textbox"), { target: { value: " /x/blocks.py " } });
    fireEvent.click(panel.getByRole("button", { name: "Add" }));
    await panel.findByText(/nope/);
    fireEvent.click(panel.getByRole("button", { name: "Add" }));
    await panel.findByText("bad.py:7 SyntaxError: oops");
    expect(sent).toEqual(["/x/blocks.py", "/x/blocks.py"]);
    expect((panel.getByRole("button", { name: /Odd/ }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(panel.getByRole("button", { name: /Gate/ }));
    await waitFor(() => expect((screen.getAllByRole("button", { name: "Undo" })[0] as HTMLButtonElement).disabled).toBe(false));
  });

  it("asks an experiment on scenes for its scene", async () => {
    const nerf = { ...source, components: [], problems: [], experiments: [{ name: "nerf.Nerf", line: 1, args: {}, doc: "", metrics: { PSNR: "higher" }, scene: true }] };
    const row = (name: string, created: number) => ({ name, created, views: 3, error: null, snapshots: [] });
    const sent: unknown[] = [];
    routes["GET /api/modules"] = () => ({ body: { enabled: true, sources: [nerf] } });
    routes["GET /api/scenes"] = () => ({ body: [row("old", 1), row("yard", 2)] });
    routes["POST /api/modules/recipes"] = (b) => { sent.push(b); return { status: 422, body: { detail: "stop" } }; };
    open("/components");
    fireEvent.click(await screen.findByRole("button", { name: "Make a recipe" }));
    expect(((await screen.findByLabelText("Scene")) as HTMLSelectElement).value).toBe("yard");
    fireEvent.click(screen.getByRole("button", { name: "Make" }));
    await screen.findByText(/stop/);
    expect(sent).toEqual([{ experiment: "nerf.Nerf", name: "Nerf", scene: "yard" }]);
  });

  it("says when they are switched off", async () => {
    routes["GET /api/modules"] = () => ({ body: { enabled: false, sources: [] } });
    open("/editor");
    await screen.findByText(/modules are off/);
  });
});

describe("dialogs start fresh", () => {
  it("offers to save a graph again after an earlier save", async () => {
    routes["POST /api/graph/validate"] = () => ({ body: { name: "new_model", task: "detect", valid: true, issues: [], nodes: [], outputs: [], groups: {}, scales: [], scale: null, layout: {} } });
    routes["POST /api/graphs"] = () => ({ body: { id: "user/models/m.yaml", valid: true } });
    open("/editor");
    await screen.findByText("Unsaved new graph");
    for (let round = 0; round < 2; round++) {
      fireEvent.click(screen.getAllByRole("button", { name: "Save" })[0]);
      const d = await dialog();
      fireEvent.click(d.getByRole("button", { name: "Save" })); // absent in round 2 when the old result stays
      await d.findByText(/Saved as user\/models\/m\.yaml/);
      fireEvent.click(d.getAllByRole("button", { name: "Close" }).at(-1)!);
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    }
  });

  it("shows only the latest result when images are added in two ways", async () => {
    const counts = { unlabeled: 1, in_progress: 0, done: 0, reviewed: 0 };
    routes["GET /api/annotate/datasets/3"] = () => ({ body: { id: 3, project_id: 1, name: "day", created_at: 1, project: { id: 1, name: "traffic", task: "detect", labels: [], tags: [], created_at: 1 }, status_counts: counts, items: 1, pending: 0, errors: 0, snapshots: [] } });
    routes["GET /api/annotate/datasets/3/items"] = () => ({ body: { items: [], next: null } });
    routes["GET /api/annotate/datasets/3/stats"] = () => ({ body: { labels: [], tags: [], boxes: 0, sizes: { small: 0, medium: 0, large: 0 }, size_hist: [], imbalance: null, status_counts: counts } });
    routes["GET /api/annotate/datasets/3/checks"] = () => ({ body: { totals: {}, issues: [], truncated: false } });
    routes["GET /api/jobs"] = () => ({ body: { jobs: [], next: null } });
    routes["GET /api/system"] = () => ({ body: { scheduler: { gpus: [] }, gpus: [] } });
    routes["POST /api/annotate/datasets/3/folder"] = () => ({ status: 422, body: { detail: "no such folder" } });
    routes["POST /api/annotate/datasets/3/upload"] = () => ({ body: { added: 2, skipped: 0 } });
    open("/data/3");
    fireEvent.click((await screen.findAllByRole("button", { name: "Add images or videos" }))[0]);
    const d = await dialog();
    fireEvent.change(d.getByRole("textbox"), { target: { value: "/nope" } });
    fireEvent.click(d.getByRole("button", { name: "Add folder" }));
    await d.findByText(/no such folder/);
    fireEvent.change(document.querySelector('[role="dialog"] input[type="file"]')!, { target: { files: [new File(["x"], "a.jpg")] } });
    expect(await d.findByRole("status")).toHaveTextContent("2");
    expect(d.queryByText(/no such folder/)).toBeNull(); // the folder's error is not this upload's
    fireEvent.click(d.getByRole("button", { name: "Add folder" }));
    await d.findByText(/no such folder/);
    expect(d.queryByRole("status")).toBeNull();
  });

  it("forgets the name and error of a cancelled pipeline copy", async () => {
    routes["GET /api/pipelines"] = () => ({ body: ["a", "b"].map((name) => ({ name, modified: 1, path: name, nodes: {} })) });
    routes["GET /api/jobs"] = () => ({ body: { jobs: [], next: null } });
    routes["POST /api/pipelines/a/duplicate"] = () => ({ status: 409, body: { detail: "it is taken" } });
    open("/pipelines");
    const copy = async (row: number) => { fireEvent.click((await screen.findAllByRole("button", { name: "Duplicate" }))[row]); return dialog(); };
    let d = await copy(0);
    fireEvent.change(d.getByRole("textbox"), { target: { value: "b" } });
    fireEvent.click(d.getByRole("button", { name: "Duplicate" }));
    await d.findByText(/it is taken/);
    fireEvent.click(d.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    d = await copy(1);
    expect(d.getByRole("textbox")).toHaveValue("");
    expect(d.queryByText(/it is taken/)).toBeNull();
  });
});

describe("classes of a project", () => {
  const counts = { unlabeled: 1, in_progress: 0, done: 0, reviewed: 0 };
  const info = (task: string) => ({ id: 3, project_id: 1, name: "day", created_at: 1, project: { id: 1, name: "p", task, labels: [], tags: [], created_at: 1 }, status_counts: counts, items: 1, pending: 0, errors: 0, snapshots: [] });

  it("points out a missing background", async () => {
    open("/data");
    fireEvent.click((await screen.findAllByRole("button", { name: "New project" }))[0]);
    const d = await dialog();
    const names = d.getByLabelText("Box labels") as HTMLTextAreaElement;
    fireEvent.change(names, { target: { value: "road, car" } });
    fireEvent.click(d.getByRole("radio", { name: /^Semantic segmentation/ }));
    fireEvent.click(d.getByRole("button", { name: "Add background" }));
    expect(names.value).toBe("background, road, car");
    expect(d.queryByRole("button", { name: "Add background" })).toBeNull();
  });

  it("trains a keypoint project on a keypoint model, and warns about a single finished file", async () => {
    routes["GET /api/recipes"] = () => ({ body: [recipe("yolox_s_voc", "detect"), recipe("resnet18_kpt", "keypoint"), recipe("simplepose_r18_coco", "keypoint", { weights: "simplepose_r18_coco" })] });
    routes["GET /api/annotate/datasets/3"] = () => ({ body: { ...info("keypoint"), status_counts: { ...counts, done: 1 } } });
    routes["GET /api/annotate/datasets/3/items"] = () => ({ body: { items: [], next: null } });
    routes["GET /api/jobs"] = () => ({ body: { jobs: [], next: null } });
    routes["GET /api/system"] = () => ({ body: { scheduler: { gpus: [] }, gpus: [] } });
    routes["GET /api/annotate/datasets/3/stats"] = () => ({ body: { labels: [], tags: [], boxes: 0, sizes: { small: 0, medium: 0, large: 0 }, size_hist: [], imbalance: null, status_counts: counts } });
    open("/data/3");
    fireEvent.click(await screen.findByRole("button", { name: "Train on it" }));
    const d = await dialog();
    await d.findByRole("option", { name: /simplepose/ });
    expect((d.getByLabelText("Model recipe") as HTMLSelectElement).value).toBe("builtin/recipes/resnet18_kpt.yaml");
    fireEvent.change(d.getByLabelText("Model recipe"), { target: { value: "builtin/recipes/simplepose_r18_coco.yaml" } });
    expect(d.getByLabelText("Initial weights")).toHaveValue("simplepose_r18_coco");
    expect(d.getByRole("alert")).toHaveTextContent(/single finished file/i);
  });

  it("takes the classes of videos from their folders and trains a video model", async () => {
    const ready = { counts: { total: 4, labeled: 4, unlabeled: 0, multiple: 0, pending: 0, not_done: 0, videos: 0 }, per_class: [], empty_classes: [], examples: {} };
    routes["GET /api/recipes"] = () => ({ body: [recipe("r2plus1d_r18_k400", "video"), recipe("r2plus1d_r18_video", "video"), recipe("resnet18_cls", "classify")] });
    routes["GET /api/annotate/datasets/3"] = () => ({ body: { ...info("video"), items: 4, status_counts: { ...counts, done: 4 } } });
    routes["GET /api/annotate/datasets/3/items"] = () => ({ body: { items: [], next: null } });
    routes["GET /api/jobs"] = () => ({ body: { jobs: [], next: null } });
    routes["GET /api/system"] = () => ({ body: { scheduler: { gpus: [] }, gpus: [] } });
    routes["GET /api/annotate/datasets/3/stats"] = () => ({ body: { labels: [], tags: [], boxes: 0, sizes: { small: 0, medium: 0, large: 0 }, size_hist: [], imbalance: null, status_counts: counts, classification: ready } });
    routes["POST /api/annotate/datasets/3/folder"] = () => ({ body: { added: 4, classed: 4 } });
    open("/data/3");
    fireEvent.click((await screen.findAllByRole("button", { name: "Add images or videos" }))[0]);
    let d = await dialog();
    fireEvent.change(d.getByRole("textbox"), { target: { value: "/set" } });
    fireEvent.click(d.getByRole("checkbox", { name: /sub-folders are the classes \(run/ }));
    fireEvent.click(d.getByRole("button", { name: "Add folder" }));
    expect(await d.findByRole("status")).toHaveTextContent("4 videos got their class.");
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "Escape" });
    fireEvent.click(await screen.findByRole("button", { name: "Train on it" }));
    d = await dialog();
    await d.findByRole("option", { name: /r2plus1d_r18_video/ });
    expect((d.getByLabelText("Model recipe") as HTMLSelectElement).value).toBe("builtin/recipes/r2plus1d_r18_video.yaml");
    expect(d.queryByRole("option", { name: /resnet18_cls/ })).toBeNull();
    expect(d.getByText(/of 4 videos will be used/)).toBeInTheDocument();
  });

  it("takes the classes from the folders", async () => {
    const sent: unknown[] = [];
    routes["GET /api/annotate/datasets/3"] = () => ({ body: info("classify") });
    routes["GET /api/annotate/datasets/3/items"] = () => ({ body: { items: [], next: null } });
    routes["GET /api/jobs"] = () => ({ body: { jobs: [], next: null } });
    routes["GET /api/system"] = () => ({ body: { scheduler: { gpus: [] }, gpus: [] } });
    routes["GET /api/annotate/datasets/3/stats"] = () => ({ body: { labels: [], tags: [], boxes: 0, sizes: { small: 0, medium: 0, large: 0 }, size_hist: [], imbalance: null, status_counts: counts } });
    routes["POST /api/annotate/datasets/3/folder"] = (b) => { sent.push(b); return { body: { added: 4, classed: 4 } }; };
    open("/data/3");
    fireEvent.click((await screen.findAllByRole("button", { name: "Add images or videos" }))[0]);
    const d = await dialog();
    fireEvent.change(d.getByRole("textbox"), { target: { value: "/set" } });
    fireEvent.click(d.getByRole("checkbox", { name: /sub-folders are the classes/ }));
    fireEvent.click(d.getByRole("button", { name: "Add folder" }));
    expect(await d.findByRole("status")).toHaveTextContent("4 images got their class.");
    expect(sent).toEqual([{ path: "/set", recursive: true, classes: true }]);
  });
});

describe("pipeline editor", () => {
  it("does not take a check of the earlier pipeline for one of the edited pipeline", async () => {
    let answer!: (r: { body: unknown }) => void;
    const sent: unknown[] = [];
    const node = (type: string) => ({ type, category: "input", label: type, description: "", schema: {}, inputs: {}, outputs: {}, one_of_inputs: [] });
    routes["GET /api/pipeline/nodes"] = () => ({ body: { nodes: [node("video_input")], accepts: {} } });
    routes["POST /api/pipeline/validate"] = (b) => {
      const { spec, deep } = b as { spec: unknown; deep: boolean };
      if (!deep) return { body: { valid: true, issues: [] } };
      sent.push(spec);
      return new Promise((r) => { answer = r; });
    };
    open("/pipelines/edit/new");
    const status = await screen.findByTestId("pipeline-status");
    const check = async () => { fireEvent.click(screen.getByRole("button", { name: "Check" })); };
    await check();
    await waitFor(() => expect(sent).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: /video.input/i })); // edited while the check runs
    await waitFor(() => expect(screen.getByTestId("pipeline-name")).toHaveTextContent("•"));
    await act(async () => answer({ body: { valid: true, issues: [] } }));
    await screen.findByRole("button", { name: "Check" });
    expect(status).toHaveTextContent("structure OK");
    await check();
    await waitFor(() => expect(sent).toHaveLength(2));
    await act(async () => answer({ body: { valid: true, issues: [] } }));
    await waitFor(() => expect(status).toHaveTextContent("checked: ready to run"));
  });
});
