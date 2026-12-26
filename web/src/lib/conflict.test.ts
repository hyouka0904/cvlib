import { beforeEach, expect, it, vi } from "vitest";

import { adopt, careful, inConflict, Superseded, useConflict } from "./conflict";

const refused = Object.assign(new Error("changed"), { status: 409, by: "Bo" });
beforeEach(() => useConflict.setState({ asked: null }));

it("sends the adopted version and goes on from the answer's", async () => {
  adopt(1, "a");
  const send = vi.fn(async () => ({ version: "b" }));
  await careful(1, undefined, send);
  await careful(1, undefined, send);
  expect(send.mock.calls).toEqual([[{ "x-base": "a" }], [{ "x-base": "b" }]]);
  await careful(1, 3, send); // a frame has a version of its own
  expect(send.mock.calls[2]).toEqual([{}]);
});

it("asks whose labels stay", async () => {
  adopt(2, "a");
  const send = vi.fn(async (h: Record<string, string>) => { if (h["x-base"]) throw refused; return { version: "c" }; });
  const mine = careful(2, undefined, send);
  await vi.waitFor(() => expect(inConflict()).toBe(true));
  expect(useConflict.getState().asked!.by).toBe("Bo");
  useConflict.getState().asked!.answer(true);
  expect(await mine).toEqual({ version: "c" });

  const theirs = careful(2, undefined, send);
  await vi.waitFor(() => expect(inConflict()).toBe(true));
  useConflict.getState().asked!.answer(false);
  await expect(theirs).rejects.toBeInstanceOf(Superseded);
  expect(inConflict()).toBe(false);
});

it("passes other errors on", async () => {
  await expect(careful(3, undefined, async () => { throw new Error("offline"); })).rejects.toThrow("offline");
  expect(inConflict()).toBe(false);
});
