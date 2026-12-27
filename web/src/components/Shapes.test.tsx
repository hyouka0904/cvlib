import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ann, type Ann } from "../lib/annotate";
import { Annotate } from "../pages/Annotate";
import { named } from "./Shapes";

afterEach(() => vi.restoreAllMocks());
globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

const box = (geometry: number[], more = {}) => ({ shape_type: "bbox", geometry, label_id: 1, attributes: {}, source: "manual", status: "accepted", ...more }) as unknown as Ann;
const row = (n: number, w = 10) => [...Array(n).keys()].map((at) => ({ ann: box([at * 20, 50, w, 10]), at, key: `i:${at}` }));
const at = (x: ReturnType<typeof named>) => x.map((v) => v.shape.at);

it("names every one of a few shapes, and of many those with room, the selected one and what is on the canvas", () => {
  const all = { s: 1, ox: 0, oy: 0 };
  expect(at(named(row(300), all, [0, 0], -1, null))).toHaveLength(300);
  expect(at(named(row(301), all, [0, 0], 7, null))).toEqual([7]);
  expect(at(named(row(301), { ...all, s: 3 }, [0, 0], -1, null))).toHaveLength(301); // zoomed in: 30 px wide
  expect(at(named(row(301), { s: 3, ox: -6000, oy: 0 }, [600, 400], -1, null))).toEqual([...Array(17).keys()].map((i) => 94 + i)); // 400 px to the left on
  expect(at(named(row(301), { s: 3, ox: 0, oy: -200 }, [600, 400], -1, null))).toEqual([]);
  expect(named(row(3), all, [0, 0], -1, { at: 1, geometry: [5, 6, 7, 8] })[1]).toMatchObject({ x: 5, y: 6 }); // where it is dragged to
});

it("draws no shape again for a mouse move, and only the changed one for an edit", async () => {
  setLang("en");
  const reads = [0, 0, 0];
  const anns = reads.map((_, i) => { const a = box([i * 100, 10, 50, 50]), g = a.geometry; Object.defineProperty(a, "source", { enumerable: true, get: () => { reads[i]++; return "manual"; } }); a.geometry = g; return a; });
  const item = { id: 1, dataset_id: 1, kind: "image", path: "/1.jpg", name: "1.jpg", width: 400, height: 100, frames: 0, fps: 0, status: "in_progress", updated_at: 0 };
  vi.spyOn(ann, "dataset").mockResolvedValue({ id: 1, name: "d", snapshots: [], project: { id: 1, name: "p", task: "detect", tags: [], labels: [{ id: 1, name: "car", color: "#f00", attributes: [] }] } } as never);
  vi.spyOn(ann, "items").mockResolvedValue({ items: [item], next: null, total: 1 } as never);
  vi.spyOn(ann, "item").mockResolvedValue({ item, annotations: anns, prev: null, next: null } as never);
  vi.spyOn(ann, "save").mockImplementation(async (_id, a) => ({ item, annotations: a }) as never);
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false, structuralSharing: false } } })}>
      <MemoryRouter initialEntries={["/annotate/1"]}><Routes><Route path="/annotate/:id" element={<Annotate />} /></Routes></MemoryRouter>
    </QueryClientProvider>,
  );
  const canvas = await screen.findByRole("application");
  await waitFor(() => expect(canvas.querySelectorAll("text")).toHaveLength(3));
  reads.fill(0);
  fireEvent.pointerMove(canvas, { clientX: 70, clientY: 80 });
  fireEvent.wheel(canvas.parentElement!, { deltaY: 100 });
  expect(await screen.findByText(/· 86%/)).toBeTruthy();
  expect(reads).toEqual([0, 0, 0]);
  fireEvent.click(screen.getAllByRole("button", { name: "car" }).at(-1)!); // the last one of the list
  await waitFor(() => expect(reads[2]).toBeGreaterThan(0));
  expect(reads.slice(0, 2)).toEqual([0, 0]);
});
