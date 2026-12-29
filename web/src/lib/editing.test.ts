import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Item } from "./annotate";
import { inConflict, Superseded } from "./conflict";
import { Editing, type Sent } from "./editing";

const item = (id: number) => ({ id, status: "unlabeled" }) as Item;
interface Call extends Sent<string> { done: (more?: Partial<Item>) => Promise<void>; fail: (e: Error) => Promise<void> }
const settle = () => vi.advanceTimersByTimeAsync(0);

/** A session whose saves are answered by the test. */
function start(more = {}) {
  const calls: Call[] = [], messages: string[] = [];
  const reload = vi.fn(async () => { s.open({ item: item(1), value: "theirs", version: "2" }); });
  const s = new Editing<string>({
    send: (job) => new Promise((ok, no) => {
      calls.push({ ...job, done: async (m = {}) => { ok({ ...job.item, ...m }); await settle(); }, fail: async (e) => { no(e); await settle(); } });
    }),
    reload, failed: (m) => messages.push(m), delay: 1000, limit: 3, ...more,
  });
  s.open({ item: item(1), value: "a", version: "1" });
  return { s, calls, messages, reload };
}

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

describe("undo", () => {
  it("goes back and forth, keeps a drag as one step and only so many steps", () => {
    const { s } = start();
    s.edit("b"); s.edit("c", 1); s.edit("d", 1); s.edit("e", 1);
    s.undo(); expect(s.state).toMatchObject({ value: "b", canUndo: true, canRedo: true });
    s.undo(); expect(s.state).toMatchObject({ value: "a", canUndo: false });
    s.redo(); s.redo(); expect(s.state).toMatchObject({ value: "e", canRedo: false });
    s.edit("f", 1); s.undo(); expect(s.state.value).toBe("e"); // not the same drag any more
    for (const v of "ghijk") s.edit(v);
    for (let i = 0; i < 9; i++) s.undo();
    expect(s.state.value).toBe("h");
  });

  it("takes no edit while the labels are on their way", () => {
    const { s } = start();
    s.open({ item: item(2), value: null });
    s.edit("x"); s.undo(); s.touch();
    expect(s.state).toMatchObject({ value: null, save: "saved" });
    expect(s.losable).toBe(false);
  });
});

describe("saving", () => {
  it("saves a moment after the last edit", async () => {
    const { s, calls } = start();
    s.edit("b");
    await vi.advanceTimersByTimeAsync(900);
    s.edit("c");
    await vi.advanceTimersByTimeAsync(900);
    expect(calls).toHaveLength(0);
    await vi.advanceTimersByTimeAsync(100);
    expect(calls.map((c) => [c.value, c.stored])).toEqual([["c", "a"]]);
    expect(s.state.save).toBe("saving");
    await calls[0].done({ status: "in_progress" });
    expect(s.state).toMatchObject({ save: "saved", item: { status: "in_progress" } });
  });

  it("runs one save at a time, and an edit made meanwhile goes with the next", async () => {
    const { s, calls } = start();
    s.edit("b"); void s.flush(); await settle();
    s.edit("c"); void s.flush(); await settle();
    expect(calls).toHaveLength(1);
    expect(s.losable).toBe(true);
    await calls[0].done();
    expect(calls.map((c) => [c.value, c.stored])).toEqual([["b", "a"], ["c", "b"]]);
    await calls[1].done();
    expect(s.losable).toBe(false);
  });

  it("keeps what could not be saved, with its status, and tries it with the next save", async () => {
    const { s, calls, messages } = start();
    s.edit("b");
    const left = s.flush("done"); await settle();
    await calls[0].fail(new Error("disk full"));
    expect(await left).toBe(false);
    expect(messages).toEqual(["disk full"]);
    expect(s.state.save).toBe("error");
    expect(s.losable).toBe(true);
    void s.flush(); await settle();
    expect(calls[1]).toMatchObject({ value: "b", stored: null, status: "done" }); // a part may be stored: send it all
    await calls[1].done();
    expect(s.state.save).toBe("saved");
  });

  it("saves what was left without asking, and shows it again when it comes back", async () => {
    const { s, calls } = start();
    s.edit("b");
    s.open({ item: item(2), value: "x", version: "1" }); await settle(); // browser back
    expect(calls[0]).toMatchObject({ item: { id: 1 }, value: "b" });
    await calls[0].fail(new Error("no network"));
    expect(s.state).toMatchObject({ item: { id: 2 }, value: "x" });
    s.edit("y");
    const left = s.flush("done"); await settle();
    expect(calls[1].item.id).toBe(1);
    await calls[1].fail(new Error("no network"));
    expect(calls[2]).toMatchObject({ item: { id: 2 }, value: "y", status: "done" });
    await calls[2].done();
    expect(await left).toBe(true); // the item in front of the user is stored
    expect(s.state.save).toBe("error"); // the other one is not
    s.open({ item: item(1), value: "a", version: "1" }); await settle();
    expect(s.state).toMatchObject({ value: "b", canUndo: true });
  });

  it("gives up on an item that is gone once nobody looks at it", async () => {
    const { s, calls } = start();
    s.edit("b");
    s.open({ item: item(2), value: "x", version: "1" }); await settle();
    await calls[0].fail(Object.assign(new Error("no item 1"), { status: 404 }));
    expect(s.losable).toBe(false);
  });

  it("sends a status without an edit, and an unchanged value that was confirmed", async () => {
    const { s, calls } = start();
    void s.flush(); await settle();
    expect(calls).toHaveLength(0);
    void s.flush("done"); await settle();
    expect(calls[0]).toMatchObject({ value: "a", stored: "a", status: "done" });
    await calls[0].done();
    s.touch(); void s.flush(); await settle();
    expect(calls[1]).toMatchObject({ value: "a", status: undefined });
  });

  it("sets a status that is not part of the labels after they are saved", async () => {
    const setStatus = vi.fn(async () => {});
    const { s, calls } = start({ setStatus });
    s.edit("b");
    const left = s.flush("done"); await settle();
    expect(calls[0].status).toBeUndefined();
    expect(setStatus).not.toHaveBeenCalled();
    await calls[0].done();
    expect(await left).toBe(true);
    expect(setStatus).toHaveBeenCalledTimes(1);
    expect(s.state.item?.status).toBe("done");
  });

  it("keeps the frames of a video apart", async () => {
    const { s, calls } = start();
    s.open({ item: item(1), frame: 0, value: "p", version: "1" });
    s.edit("q");
    s.open({ item: item(1), frame: 1, value: "r", version: "1" });
    s.edit("s"); await settle();
    await calls[0].done();
    void s.flush(); await settle();
    expect(calls.map((c) => [c.frame, c.value])).toEqual([[0, "q"], [1, "s"]]);
    expect(s.isWaiting(1, 1)).toBe(true);
    s.discard();
    expect(s.isWaiting(1, 1)).toBe(false);
  });
});

describe("somebody else's labels", () => {
  it("take the place of the edit, of edits made on it since, and of a status asked for since", async () => {
    const { s, calls, reload } = start();
    s.edit("b"); const first = s.flush(); await settle();
    s.edit("c"); const second = s.flush("done");
    let shown = () => {};
    reload.mockImplementation(async () => {
      expect(inConflict()).toBe(true);
      expect(s.holds(1)).toBe(false);
      s.edit("d"); // lost on purpose: made on the old labels
      await new Promise<void>((done) => { shown = done; });
      s.open({ item: item(1), value: "theirs", version: "2" });
    });
    await calls[0].fail(new Superseded("changed"));
    shown();
    expect([await first, await second]).toEqual([false, false]);
    expect(inConflict()).toBe(false);
    expect(s.state).toMatchObject({ value: "theirs", canUndo: false, save: "saved" });
    await vi.advanceTimersByTimeAsync(5000);
    expect(calls).toHaveLength(1);
    s.edit("e"); void s.flush(); await settle();
    expect(calls[1]).toMatchObject({ value: "e", stored: "theirs" });
  });

  it("are not loaded for an item that is not open any more", async () => {
    const { s, calls, reload } = start();
    s.edit("b");
    s.open({ item: item(2), value: "x", version: "1" }); await settle();
    await calls[0].fail(new Superseded("changed"));
    expect(reload).not.toHaveBeenCalled();
    expect(s.state).toMatchObject({ item: { id: 2 }, value: "x", save: "saved" });
  });
});
