import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ann, type Ann, type DatasetInfo, type Item } from "../lib/annotate";
import { clampMove, KeypointAnnotate } from "./KeypointAnnotate";

describe("clampMove", () => {
  it("keeps a box inside the image", () => {
    expect(clampMove(-5, 10, 100)).toBe(0);
    expect(clampMove(95, 10, 100)).toBe(90);
    expect(clampMove(40, 10, 100)).toBe(40);
  });
  it("lets a box larger than the image move while it still covers it, instead of jumping", () => {
    expect(clampMove(-10, 120, 100)).toBe(-10);
    expect(clampMove(5, 120, 100)).toBe(0);
    expect(clampMove(-30, 120, 100)).toBe(-20);
  });
});

const item: Item = {
  id: 1, dataset_id: 1, kind: "image", path: "/d/1.jpg", name: "1.jpg", width: 100, height: 80, frames: 0, fps: 0,
  status: "in_progress", n_ann: 1, n_pending: 0, fp: 0, fn: 0, updated_at: 0,
};
const dataset = {
  id: 1, project_id: 1, name: "d", created_at: 0, items: 1, pending: 0, errors: 0, snapshots: [],
  status_counts: { unlabeled: 0, in_progress: 1, done: 0, reviewed: 0 },
  project: {
    id: 1, name: "p", task: "keypoint", tags: [],
    labels: [{ id: 1, name: "kite", color: "#fff", attributes: [], skeleton: { keypoints: ["a", "b"], edges: [[0, 1]], flip_pairs: [] } }],
  },
} as unknown as DatasetInfo;
const inst: Ann = {
  shape_type: "keypoints", geometry: [10, 10, 40, 30], label_id: 1, source: "manual", status: "accepted", confidence: null, flag: "",
  attributes: { keypoints: [20, 20, 2, 30, 30, 2], kp_state: ["", ""], kp_conf: [null, null] },
};

describe("keypoint editor box handles", () => {
  afterEach(() => vi.restoreAllMocks());
  globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

  it("never saves a box squeezed to zero width or height by a corner drag", async () => {
    setLang("en");
    vi.spyOn(ann, "item").mockResolvedValue({ item, annotations: [inst], prev: null, next: null });
    const save = vi.spyOn(ann, "save").mockImplementation(async (_id, anns) => ({ item, annotations: anns }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><MemoryRouter><KeypointAnnotate id={1} dataset={dataset} /></MemoryRouter></QueryClientProvider>);
    const canvas = await screen.findByTestId("kpt-canvas");
    Object.assign(canvas, { setPointerCapture: () => {}, getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 80 }) });
    fireEvent.click(screen.getByTestId("kpt-mode-box"));
    // screen px per image px with the default 800 x 600 stage: min((800 - 24) / 100, (600 - 24) / 80)
    const s = 7.2;
    fireEvent.pointerDown(screen.getByTestId("kpt-corner-3"), { button: 0, pointerId: 1, clientX: 50 * s, clientY: 40 * s });
    fireEvent.pointerMove(canvas, { pointerId: 1, clientX: 10 * s, clientY: 40 * s }); // onto the left edge: width 0
    fireEvent.pointerUp(canvas, { pointerId: 1 });
    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    await waitFor(() => expect(save).toHaveBeenCalled());
    const [x, , w, h] = save.mock.calls.at(-1)![1].find((a) => a.shape_type === "keypoints")!.geometry;
    expect(x).toBeCloseTo(10);
    expect(w).toBeGreaterThanOrEqual(2);
    expect(h).toBeCloseTo(30);
  });
});

describe("keypoint editor on a video", () => {
  afterEach(() => vi.restoreAllMocks());
  const clip: Item = { ...item, id: 7, kind: "video", name: "v.mp4", frames: 10, fps: 5 };
  const at = (track: number, frame: number, source = "model"): Ann => ({
    ...inst, id: track * 100 + frame, track_id: track, frame, source,
    attributes: { keypoints: [20 + frame, 20, 2, 30, 30, 2], kp_state: ["pending", "pending"], kp_conf: [0.9, 0.8] },
  });

  function open(db: Record<number, Ann[]>) {
    setLang("en");
    vi.spyOn(ann, "item").mockImplementation(async (_id, _s, frame) => ({ item: clip, annotations: db[frame ?? 0] ?? [], prev: null, next: null }));
    const save = vi.spyOn(ann, "save").mockImplementation(async (_id, anns, _s, frame) => { db[frame!] = anns; return { item: clip, annotations: anns }; });
    vi.spyOn(ann, "keypointFrames").mockImplementation(async () => ({
      frames: Object.entries(db).map(([f, a]) => ({ frame: Number(f), instances: a.length, usable: 0, pending: a.length })),
      tracks: [1, 2].map((id) => ({ track_id: id, first: 2, last: 3, instances: 2, pending: 4 })),
    }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><MemoryRouter initialEntries={["/annotate/7?frame=2"]}><KeypointAnnotate id={7} dataset={dataset} /></MemoryRouter></QueryClientProvider>);
    return save;
  }
  const key = (k: string) => fireEvent.keyDown(window, { key: k });

  it("saves the frame it leaves, follows the track and keeps the point", async () => {
    const save = open({ 2: [at(1, 2), at(2, 2)], 3: [at(2, 3), at(1, 3)] });
    await screen.findByTestId("kpt-point-0-0");
    await waitFor(() => expect(screen.getByTestId("kpt-frame")).toHaveTextContent("2 / 9"));
    key("]"); // point 2 of track 1
    key("a");
    key("[");
    key(".");
    await waitFor(() => expect(screen.getByTestId("kpt-frame")).toHaveTextContent("3 / 9"));
    expect(save).toHaveBeenCalledTimes(1);
    expect(save.mock.calls[0][3]).toBe(2);
    expect(save.mock.calls[0][1][0].attributes.kp_state).toEqual(["pending", ""]);
    expect(screen.getByText("Points of #1")).toBeInTheDocument(); // the second instance on this frame
    expect(screen.getByRole("img", { name: "v.mp4" })).toHaveAttribute("src", "/api/annotate/items/7/frame/3");
  });

  it("leaves a marker for a deleted prediction and removes a person's own instance", async () => {
    const save = open({ 2: [at(1, 2), at(2, 2, "manual")] });
    fireEvent.click(await screen.findByRole("button", { name: "Delete instance #1" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete instance #2" }));
    expect(screen.queryAllByTestId("kpt-instance")).toHaveLength(0);
    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    await waitFor(() => expect(save).toHaveBeenCalled());
    const sent = save.mock.calls.at(-1)![1];
    expect(sent.map((a) => [a.track_id, a.attributes._deleted])).toEqual([[1, true]]);
  });

  it("copies the tracks a frame lacks as predictions, and changes a Track ID from here on", async () => {
    const save = open({ 2: [at(1, 2)], 1: [at(1, 1), { ...at(2, 1, "manual"), attributes: { keypoints: [5, 6, 1, 0, 0, 0], kp_state: ["", "rejected"], kp_conf: [null, null] } }] });
    const change = vi.spyOn(ann, "changeTrack").mockResolvedValue({ changed: 1 });
    await screen.findByTestId("kpt-point-0-0");
    await waitFor(() => expect(screen.getByRole("button", { name: "Copy from the last labelled frame" })).toBeEnabled());
    key("c");
    await screen.findByText("Points of #2");
    fireEvent.change(screen.getByLabelText("New Track ID"), { target: { value: "5" } });
    fireEvent.click(screen.getByRole("button", { name: "Change" }));
    await waitFor(() => expect(change).toHaveBeenCalledWith(7, { track_id: 2, to: 5, start: 2 }));
    const copied = save.mock.calls.at(-1)![1][1];
    expect([copied.track_id, copied.frame, copied.attributes.keypoints, copied.attributes.kp_state]).toEqual([2, 2, [5, 6, 1, 0, 0, 0], ["pending", "rejected"]]);
  });
});
