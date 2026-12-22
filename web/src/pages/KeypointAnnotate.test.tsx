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
