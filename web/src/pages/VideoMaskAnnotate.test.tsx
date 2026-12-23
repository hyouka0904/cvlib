import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ann, type DatasetInfo, type Item, type MaskFrames } from "../lib/annotate";
import { api } from "../lib/api";
import { VideoMaskAnnotate } from "./VideoMaskAnnotate";

const W = 4, H = 3, N = W * H;
const item: Item = { id: 1, dataset_id: 1, kind: "video", path: "/d/1.mp4", name: "1.mp4", width: W, height: H, frames: 6, fps: 10, status: "in_progress", n_ann: 0, n_pending: 0, fp: 0, fn: 0, updated_at: 0 };
const dataset = { id: 1, name: "train", snapshots: [], status_counts: {}, project: { id: 1, name: "p", task: "vos", labels: [], tags: [] } } as unknown as DatasetInfo;
globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

const fill = (v: number) => new Uint8Array(N).fill(v);
type Stored = Map<number, { data: Uint8Array; state: "confirmed" | "propagated" }>;

async function open(stored: Stored, save?: (frame: number) => void) {
  setLang("en");
  vi.spyOn(ann, "item").mockResolvedValue({ item, annotations: [], prev: null, next: null });
  vi.spyOn(ann, "items").mockResolvedValue({ items: [], total: 0 } as never);
  vi.spyOn(api, "recipes").mockResolvedValue([]);
  vi.spyOn(api, "jobs").mockResolvedValue({ jobs: [], next: null });
  vi.spyOn(ann, "maskFrames").mockImplementation(async (): Promise<MaskFrames> => ({
    frames: [...stored].sort((a, b) => a[0] - b[0]).map(([frame, m]) => ({ frame, state: m.state, objects: [...new Set(m.data)].filter(Boolean) })), objects: [1],
  }));
  vi.spyOn(ann, "frameMask").mockImplementation(async (_id, f) => stored.get(f) ?? { data: fill(0), state: "" });
  const saves: [number, number][] = [];
  vi.spyOn(ann, "saveFrameMask").mockImplementation(async (_id, f, data) => { save?.(f); saves.push([f, data[0]]); stored.set(f, { data, state: "confirmed" }); return item; });
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><VideoMaskAnnotate id={1} dataset={dataset} /></MemoryRouter></QueryClientProvider>);
  const canvas = await screen.findByTestId("mask-canvas");
  const scale = parseFloat((canvas.parentElement as HTMLElement).style.width) / W;
  const paint = () => { // the whole picture
    const at = { clientX: 2 * scale, clientY: 1.5 * scale, button: 0, pointerId: 1 };
    fireEvent.keyDown(window, { key: "b" });
    fireEvent.change(screen.getByLabelText("Brush size"), { target: { value: "50" } });
    fireEvent.pointerDown(canvas, at); fireEvent.pointerUp(canvas, at);
  };
  return { saves, paint };
}
const key = (k: string, extra = {}) => fireEvent.keyDown(window, { key: k, ...extra });
const state = (text: string) => waitFor(() => expect(screen.getByTestId("frame-state")).toHaveTextContent(text));

describe("video mask editor", () => {
  beforeEach(() => vi.stubGlobal("Image", class { onload?: () => void; set src(_: string) { queueMicrotask(() => this.onload?.()); } }));
  afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

  it("keeps the edit of a frame that could not be saved while others are drawn on", async () => {
    let broken = true;
    const stored: Stored = new Map();
    const { saves, paint } = await open(stored, () => { if (broken) throw new Error("disk full"); });
    await state("no mask");
    paint();
    key(".");
    await waitFor(() => expect(screen.getByTestId("mask-save")).toHaveTextContent("Not saved"));
    await state("no mask");
    paint();
    key("s", { ctrlKey: true });
    await waitFor(() => expect(screen.getByTestId("mask-save")).toHaveTextContent("Not saved"));
    key(",");
    await waitFor(() => expect(screen.getByText("100%")).toBeInTheDocument()); // the first frame shows what was drawn
    broken = false;
    key("s", { ctrlKey: true });
    await waitFor(() => expect(saves).toEqual([[0, 1], [1, 1]]));
    await state("confirmed");
  });

  it("confirms propagated frames one after another and says nothing about empty ones", async () => {
    const stored: Stored = new Map([[0, { data: fill(1), state: "confirmed" }], [2, { data: fill(1), state: "propagated" }], [4, { data: fill(1), state: "propagated" }]]);
    const { saves } = await open(stored);
    await state("confirmed");
    await waitFor(() => expect(screen.getByTestId("n-propagated")).toHaveTextContent("2"));
    key("Enter"); await state("propagated");
    key("Enter");
    await waitFor(() => expect(saves).toEqual([[2, 1]]));
    await state("propagated");
    key("Enter");
    await state("no mask"); // the last frame
    key("Enter");
    await waitFor(() => expect(saves).toEqual([[2, 1], [4, 1]]));
    key("c"); // no object is visible: said on purpose
    await waitFor(() => expect(saves.at(-1)).toEqual([5, 0]));
  });
});
