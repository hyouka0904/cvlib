import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ann, type DatasetInfo, type Item } from "../lib/annotate";
import { inConflict, Superseded } from "../lib/conflict";
import { Annotate } from "./Annotate";

const item: Item = {
  id: 1, dataset_id: 1, kind: "image", path: "/d/1.jpg", name: "1.jpg", width: 40, height: 30, frames: 0, fps: 0,
  status: "in_progress", n_ann: 0, n_pending: 0, fp: 0, fn: 0, updated_at: 0,
};
const dataset = {
  id: 1, project_id: 1, name: "d", created_at: 0, items: 1, pending: 0, errors: 0, snapshots: [],
  status_counts: { unlabeled: 0, in_progress: 1, done: 0, reviewed: 0 },
  project: { id: 1, name: "p", task: "detect", tags: [], labels: [{ id: 1, name: "car", color: "#f00", attributes: [] }] },
} as unknown as DatasetInfo;

describe("segments of a long video", () => {
  afterEach(() => vi.restoreAllMocks());
  it("marks one with I, a move and a class, changes it, and refuses to go over it", async () => {
    setLang("en");
    const film = { ...item, kind: "video", frames: 1000, fps: 10, name: "1.mp4" } as Item;
    const tags = [{ id: 1, name: "run", color: "#f00" }, { id: 2, name: "jump", color: "#0f0" }];
    vi.spyOn(ann, "dataset").mockResolvedValue({ ...dataset, project: { ...dataset.project, task: "video", labels: [], tags } } as never);
    vi.spyOn(ann, "items").mockResolvedValue({ items: [film], next: null, total: 1 } as never);
    vi.spyOn(ann, "item").mockResolvedValue({ item: film, annotations: [], prev: null, next: null } as never);
    const save = vi.spyOn(ann, "save").mockImplementation(async (_id, anns) => ({ item: film, annotations: anns }));
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={["/annotate/1"]}><Routes><Route path="/annotate/:id" element={<Annotate />} /></Routes></MemoryRouter>
      </QueryClientProvider>,
    );
    await screen.findByTestId("cuts-panel");
    const key = (k: string, more = {}) => fireEvent.keyDown(window, { key: k, ...more });
    const saved = async (want: unknown) => { key("s", { ctrlKey: true }); await waitFor(() => expect(save.mock.lastCall?.[1].map((a) => [a.geometry, a.label_id])).toEqual(want)); };
    key("Enter"); // nothing to finish yet
    key("ArrowRight", { shiftKey: true }); // one second on
    key("i");
    for (let i = 0; i < 3; i++) key("ArrowRight", { shiftKey: true });
    key("2");
    await saved([[[10, 40], 2]]);
    key("1"); // no whole class next to a segment
    expect(await screen.findByText(/no class of its own/)).toBeTruthy();
    key("i"); key(","); key("1");
    expect(await screen.findByText(/11–41 already have a segment/)).toBeTruthy();
    key("Escape");
    fireEvent.click(screen.getByRole("button", { name: "jump 11–41" }));
    key("1");
    key("o"); // the click went to the start of the lane
    await saved([[[10, 10], 1]]);
    fireEvent.change(screen.getByLabelText("Frame"), { target: { value: "20" } });
    screen.getByLabelText("Frame").focus(); // the slider keeps the focus: the keys work on
    fireEvent.keyDown(screen.getByLabelText("Frame"), { key: "o" });
    await saved([[[10, 20], 1]]);
    key("Delete");
    await saved([]);
    key("1"); // now the whole video has the class
    await saved([[[], 1]]);
  });
});

describe("somebody else's labels taken instead of one's own", () => {
  afterEach(() => vi.restoreAllMocks());
  it("takes no key until they are on the screen, and drops what was built on the old ones", async () => {
    setLang("en");
    const film = { ...item, kind: "video", frames: 10, fps: 10, name: "1.mp4" } as Item;
    const tags = ["run", "jump", "wave"].map((name, i) => ({ id: i + 1, name, color: "#f00" }));
    const tag = (label_id: number) => ({ shape_type: "tag", geometry: [], label_id, attributes: {}, source: "manual", status: "accepted" });
    vi.spyOn(ann, "dataset").mockResolvedValue({ ...dataset, project: { ...dataset.project, task: "video", labels: [], tags } } as never);
    vi.spyOn(ann, "items").mockResolvedValue({ items: [film], next: null, total: 1 } as never);
    let theirs!: () => void;
    let changed = false;
    vi.spyOn(ann, "item").mockImplementation(async () => (!changed ? { item: film, annotations: [], prev: null, next: null } as never : new Promise((done) => { theirs = () => done({ item: film, annotations: [tag(3)], prev: null, next: null } as never); })));
    let refuse!: () => void;
    const save = vi.spyOn(ann, "save").mockImplementationOnce(() => new Promise((_, no) => { refuse = () => { changed = true; no(new Superseded("changed")); }; }))
      .mockImplementation(async (_id, anns) => ({ item: film, annotations: anns }));
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={["/annotate/1"]}><Routes><Route path="/annotate/:id" element={<Annotate />} /></Routes></MemoryRouter>
      </QueryClientProvider>,
    );
    await screen.findByTestId("cuts-panel");
    const key = (k: string, more = {}) => fireEvent.keyDown(window, { key: k, ...more });
    key("1"); key("s", { ctrlKey: true });
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    key("2"); // while the save is on its way
    await act(async () => refuse());
    await waitFor(() => expect(theirs).toBeTruthy());
    expect(inConflict()).toBe(true);
    key("1"); // nothing to edit yet
    await act(async () => theirs());
    await waitFor(() => expect(inConflict()).toBe(false));
    await new Promise((r) => setTimeout(r, 900)); // longer than the wait before a save
    expect(save).toHaveBeenCalledTimes(1);
    key("2"); key("s", { ctrlKey: true }); // the very next key counts
    await waitFor(() => expect(save.mock.calls[1]?.[1].map((a) => a.label_id)).toEqual([2]));
  });
});

describe("shape editor saving", () => {
  afterEach(() => vi.restoreAllMocks());
  globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

  it("sends one save at a time, so an older save can never land after a newer one", async () => {
    setLang("en");
    vi.spyOn(ann, "item").mockResolvedValue({ item, annotations: [], prev: null, next: null });
    vi.spyOn(ann, "dataset").mockResolvedValue(dataset);
    vi.spyOn(ann, "items").mockResolvedValue({ items: [item], next: null, total: 1 } as never);
    const pending: (() => void)[] = [];
    const save = vi.spyOn(ann, "save").mockImplementation((_id, anns) =>
      new Promise((resolve) => { pending.push(() => resolve({ item, annotations: anns })); }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={["/annotate/1"]}><Routes><Route path="/annotate/:id" element={<Annotate />} /></Routes></MemoryRouter>
      </QueryClientProvider>,
    );
    await screen.findByLabelText(/Image canvas/);
    fireEvent.keyDown(window, { key: "Enter" }); // mark done: saves
    fireEvent.keyDown(window, { key: "Enter" }); // a second save while the first is on its way
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    await new Promise((r) => setTimeout(r, 30));
    expect(save).toHaveBeenCalledTimes(1); // the second one waits
    await act(async () => pending[0]());
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
    await act(async () => pending[1]());
  });

  it("asks what predictions are before it finishes an image over them", async () => {
    setLang("en");
    const guess = { shape_type: "bbox", geometry: [1, 1, 9, 9], label_id: 1, attributes: {}, source: "model", status: "pending", confidence: 0.9 };
    vi.spyOn(ann, "dataset").mockResolvedValue(dataset);
    vi.spyOn(ann, "items").mockResolvedValue({ items: [item], next: null, total: 1 } as never);
    const load = vi.spyOn(ann, "item").mockResolvedValue({ item, annotations: [guess], prev: null, next: null } as never);
    const save = vi.spyOn(ann, "save").mockImplementation(async (_id, anns) => ({ item, annotations: anns }));
    const show = () => render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={["/annotate/1"]}><Routes><Route path="/annotate/:id" element={<Annotate />} /></Routes></MemoryRouter>
      </QueryClientProvider>,
    );
    const first = show();
    await screen.findByLabelText(/Image canvas/);
    expect(fireEvent.keyDown(window, { key: "Enter" })).toBe(false); // the key must not press the dialog's button as well
    await screen.findByText(/1 prediction has not been accepted/);
    expect(save).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Accept and finish" }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save.mock.calls[0][1].map((a) => a.status)).toEqual(["accepted"]);
    expect(save.mock.calls[0][2]).toBe("done");
    first.unmount();

    const second = show();
    await screen.findByLabelText(/Image canvas/);
    fireEvent.keyDown(window, { key: "Enter" });
    fireEvent.click(await screen.findByRole("button", { name: "Remove them and finish" }));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
    expect(save.mock.calls[1][1].filter((a) => a.status === "pending" || a.status === "accepted")).toEqual([]);
    second.unmount();

    load.mockResolvedValue({ item, annotations: [{ ...guess, flag: "fp" }], prev: null, next: null } as never); // of an error analysis
    show();
    await screen.findByLabelText(/Image canvas/);
    fireEvent.keyDown(window, { key: "Enter" });
    await waitFor(() => expect(save).toHaveBeenCalledTimes(3));
  });
});
