import { describe, expect, it } from "vitest";
import { typesText } from "../components/MaskStage";

const input = (type: string) => Object.assign(document.createElement("input"), { type });

describe("typesText", () => {
  it("leaves the editor keys to radios, checkboxes and sliders", () => {
    for (const type of ["radio", "checkbox", "range"]) expect(typesText(input(type))).toBe(false);
    expect(typesText(document.createElement("button"))).toBe(false);
    expect(typesText(null)).toBe(false);
  });
  it("keeps the keys in fields that take text", () => {
    expect(typesText(input("text"))).toBe(true);
    expect(typesText(input("number"))).toBe(true);
    expect(typesText(document.createElement("textarea"))).toBe(true);
    expect(typesText(document.createElement("select"))).toBe(true);
  });
});

// ------------------------------------------------------------------ saving
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ann, type DatasetInfo, type Item } from "../lib/annotate";
import { MaskAnnotate } from "./MaskAnnotate";

const W = 4, H = 3;
const itemRow = (id: number): Item => ({
  id, dataset_id: 1, kind: "image", path: `/d/${id}.jpg`, name: `${id}.jpg`, width: W, height: H, frames: 0, fps: 0,
  status: "in_progress", n_ann: 0, n_pending: 0, fp: 0, fn: 0, updated_at: 0,
});
const dataset = {
  id: 1, project_id: 1, name: "train", created_at: 0, items: 1, pending: 0, errors: 0, snapshots: [],
  status_counts: { unlabeled: 0, in_progress: 1, done: 0, reviewed: 0 },
  project: { id: 1, name: "p", task: "semantic_seg", labels: [{ id: 1, name: "sky", color: "#3060ff", attributes: [] }, { id: 2, name: "road", color: "#808080", attributes: [] }], tags: [] },
} as unknown as DatasetInfo;

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => { resolve = r; });
  return { promise, resolve };
}

describe("mask editor brush and smart selection", () => {
  afterEach(() => vi.restoreAllMocks());
  globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

  async function open() {
    setLang("en");
    vi.spyOn(ann, "item").mockImplementation(async (id) => ({ item: itemRow(id), annotations: [], prev: null, next: null }));
    vi.spyOn(ann, "mask").mockImplementation(async () => ({ width: W, height: H, data: new Uint8Array(W * H), exists: false }));
    const saved: Record<string, number[]> = {};
    vi.spyOn(ann, "saveMask").mockImplementation(async (id, data, layer = "label") => { saved[layer] = Array.from(data); return itemRow(id); });
    render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><MaskAnnotate id={1} dataset={dataset} /></MemoryRouter></QueryClientProvider>);
    const canvas = await screen.findByTestId("mask-canvas");
    const box = canvas.getBoundingClientRect.bind(canvas);
    const scale = parseFloat((canvas.parentElement as HTMLElement).style.width) / W;
    canvas.getBoundingClientRect = () => ({ ...box(), left: 0, top: 0 });
    const at = (x: number, y: number, extra = {}) => ({ clientX: x * scale, clientY: y * scale, button: 0, pointerId: 1, ...extra });
    return { canvas, at, saved };
  }
  const save = () => fireEvent.keyDown(window, { key: "s", ctrlKey: true });

  it("paints a stroke at once, as one undo step", async () => {
    const { canvas, at, saved } = await open();
    fireEvent.keyDown(window, { key: "b" });
    fireEvent.change(screen.getByLabelText("Brush size"), { target: { value: "1" } });
    fireEvent.pointerDown(canvas, at(0.5, 1.5));
    fireEvent.pointerMove(canvas, at(2.5, 1.5));
    expect(screen.getByTestId("mask-stroke")).toBeInTheDocument();
    fireEvent.pointerUp(canvas, at(2.5, 1.5));
    save();
    await waitFor(() => expect(saved.label).toEqual([0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]));
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    save();
    await waitFor(() => expect(saved.label.every((v) => v === 0)).toBe(true));
  });

  it("asks for the object under a click, refines it, and keeps it as a prediction", async () => {
    const { canvas, at, saved } = await open();
    const region = new Uint8Array(W * H).fill(1, 0, 2);
    const assist = vi.spyOn(ann, "assist").mockResolvedValue(region);
    fireEvent.click(screen.getByRole("radio", { name: "Smart" }));
    fireEvent.pointerDown(canvas, at(1, 1)); fireEvent.pointerUp(canvas, at(1, 1));
    await screen.findByText("2 pixels become sky");
    fireEvent.pointerDown(canvas, at(3, 2, { button: 2 }));
    await waitFor(() => expect(assist).toHaveBeenCalledTimes(2));
    expect(assist.mock.calls[1][1].map((c) => c[2])).toEqual([1, 0]);
    fireEvent.click(await screen.findByRole("button", { name: "Keep as prediction" }));
    save();
    await waitFor(() => expect(saved.pending?.slice(0, 3)).toEqual([1, 1, 0]));
    expect(saved.label?.some((v) => v) ?? false).toBe(false);
  });

  it("ignores the answer to an earlier click and shows why the model cannot run", async () => {
    const { canvas, at } = await open();
    const first = deferred<Uint8Array>();
    vi.spyOn(ann, "assist").mockImplementationOnce(() => first.promise).mockRejectedValueOnce(new Error("Segment Anything is not available"));
    fireEvent.keyDown(window, { key: "g" });
    for (let i = 0; i < 2; i++) { fireEvent.pointerDown(canvas, at(1, 1)); fireEvent.pointerUp(canvas, at(1, 1)); }
    await screen.findByText("Segment Anything is not available");
    await act(async () => first.resolve(new Uint8Array(W * H).fill(1)));
    expect(screen.queryByTestId("mask-preview")).toBeNull();
  });
});

describe("mask editor saving", () => {
  afterEach(() => vi.restoreAllMocks());
  globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

  async function open() {
    setLang("en");
    vi.spyOn(ann, "item").mockImplementation(async (id) => ({ item: itemRow(id), annotations: [], prev: null, next: null }));
    vi.spyOn(ann, "mask").mockImplementation(async () => ({ width: W, height: H, data: new Uint8Array(W * H), exists: false }));
    const calls: { id: number; data: number[]; done: (v: Item) => void }[] = [];
    vi.spyOn(ann, "saveMask").mockImplementation((id, data) => {
      const d = deferred<Item>();
      calls.push({ id, data: Array.from(data), done: d.resolve });
      return d.promise;
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const page = (id: number) => <QueryClientProvider client={client}><MemoryRouter><MaskAnnotate id={id} dataset={dataset} /></MemoryRouter></QueryClientProvider>;
    const { rerender } = render(page(1));
    const fill = await screen.findByRole("button", { name: /Fill unlabelled with sky/ });
    await waitFor(() => expect(fill).toBeEnabled());
    return { calls, fill, switchTo: (id: number) => rerender(page(id)), clear: () => screen.getByRole("button", { name: "Clear all labels" }), status: () => screen.getByTestId("mask-save") };
  }
  const save = () => fireEvent.keyDown(window, { key: "s", ctrlKey: true });

  it("keeps an edit made while a save is on its way, and saves it next", async () => {
    const { calls, fill, clear, status } = await open();
    fireEvent.click(fill);
    save();
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0].data.every((v) => v === 1)).toBe(true);
    fireEvent.click(clear()); // painted while the first save is still running
    await act(async () => calls[0].done(itemRow(1)));
    expect(status()).toHaveTextContent("Unsaved");
    save();
    await waitFor(() => expect(calls).toHaveLength(2));
    expect(calls[1].data.every((v) => v === 0)).toBe(true);
  });

  it("sends saves one at a time, in order", async () => {
    const { calls, fill, clear } = await open();
    fireEvent.click(fill);
    save();
    await waitFor(() => expect(calls).toHaveLength(1));
    fireEvent.click(clear());
    save();
    await new Promise((r) => setTimeout(r, 20));
    expect(calls).toHaveLength(1); // the second waits for the first, so the server never gets them out of order
    await act(async () => calls[0].done(itemRow(1)));
    await waitFor(() => expect(calls).toHaveLength(2));
    expect(calls[1].data.every((v) => v === 0)).toBe(true);
    await act(async () => calls[1].done(itemRow(1)));
    await waitFor(() => expect(screen.getByTestId("mask-save")).toHaveTextContent("Saved"));
  });

  it("saves the open image's edits when another image opens without the editor's buttons (browser back)", async () => {
    const { calls, fill, switchTo, status } = await open();
    fireEvent.click(fill);
    switchTo(2);
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0].id).toBe(1);
    expect(calls[0].data.every((v) => v === 1)).toBe(true);
    await waitFor(() => expect(screen.getByRole("button", { name: /Fill unlabelled with sky/ })).toBeEnabled());
    await act(async () => calls[0].done({ ...itemRow(1), status: "done" }));
    expect(status()).toHaveTextContent("Saved"); // the late answer for image 1 does not touch image 2
    expect(screen.getByText("2.jpg")).toBeInTheDocument();
  });

  it("asks before the tab closes while edits are unsaved", async () => {
    const { calls, fill } = await open();
    const leave = () => { const e = new Event("beforeunload", { cancelable: true }); window.dispatchEvent(e); return e.defaultPrevented; };
    expect(leave()).toBe(false);
    fireEvent.click(fill);
    expect(leave()).toBe(true);
    save();
    await waitFor(() => expect(calls).toHaveLength(1));
    await act(async () => calls[0].done(itemRow(1)));
    expect(leave()).toBe(false);
  });

  it("says so when the image cannot be read, instead of failing to draw it", async () => {
    setLang("en");
    vi.spyOn(ann, "item").mockImplementation(async (id) => ({ item: { ...itemRow(id), width: 0, height: 0 }, annotations: [], prev: null, next: null }));
    vi.spyOn(ann, "mask").mockImplementation(async () => ({ width: 0, height: 0, data: new Uint8Array(0), exists: false }));
    render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><MaskAnnotate id={9} dataset={dataset} /></MemoryRouter></QueryClientProvider>);
    await waitFor(() => expect(screen.getByText(/9\.jpg cannot be read as an image/)).toBeTruthy());
  });
});
