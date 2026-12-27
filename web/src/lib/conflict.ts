/** Somebody else changed the labels a save was made from: the user says whose stay. */
import { create } from "zustand";

interface Question { by: string; answer: (mine: boolean) => void }
export const useConflict = create<{ asked: Question | null; loading: boolean }>(() => ({ asked: null, loading: false }));
/** Whether the question is on the screen, or the other version is still on its way: no key or click may edit then. */
export const inConflict = () => { const s = useConflict.getState(); return s.asked != null || s.loading; };
/** Load the other version. Until ``load`` has put it on the screen, an edit would be made on the old one and be lost. */
export async function loadTheirs(load: () => Promise<unknown>) {
  useConflict.setState({ loading: true });
  try { await load(); } finally { useConflict.setState({ loading: false }); }
}

let turn: Promise<unknown> = Promise.resolve();
/** Ask, one question after the other. ``true``: keep mine. */
export const askConflict = (by: string): Promise<boolean> => {
  const p = turn.then(() => new Promise<boolean>((done) => useConflict.setState({ asked: { by, answer: (mine) => { useConflict.setState({ asked: null }); done(mine); } } })));
  turn = p;
  return p;
};
/** The user took the other version: the edit is dropped and the page loads the item again. */
export class Superseded extends Error {}

const versions = new Map<string, string>();
const keyOf = (id: number, frame?: number) => `${id}:${frame ?? ""}`;
/** The editor shows the labels of this version now; the next save is made from it. */
export const adopt = (id: number, version: string | undefined, frame?: number) => { if (version) versions.set(keyOf(id, frame), version); else versions.delete(keyOf(id, frame)); };

/** Send a save made from the adopted version. */
export async function careful<T extends { version?: string }>(id: number, frame: number | undefined, send: (headers: Record<string, string>) => Promise<T>): Promise<T> {
  const base = versions.get(keyOf(id, frame));
  let res: T;
  try {
    res = await send(base ? { "x-base": base } : {});
  } catch (e) {
    if ((e as { status?: number }).status !== 409) throw e;
    if (!(await askConflict((e as { by?: string }).by ?? ""))) throw new Superseded((e as Error).message);
    res = await send({});
  }
  adopt(id, res.version, frame);
  return res;
}
