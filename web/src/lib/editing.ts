import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";

import type { Item, ItemStatus } from "./annotate";
import { adopt, loadTheirs, Superseded } from "./conflict";
import { commit, initHistory, redo, undo, type History } from "./editor";

/** What the labels of one item, or of one frame of a video, are while a person edits them. */
interface Doc<V> {
  item: Item;
  frame?: number;
  hist: History<V | null>; // ``null``: still on its way
  stored: V | null; // what the server has; null after a failed save, which may have stored a part
  status?: ItemStatus; // asked for with a save that failed
  superseded?: boolean; // somebody else's labels were taken instead
}
export type SaveState = "saved" | "dirty" | "saving" | "error";
export interface EditingState<V> { item: Item | null; frame?: number; value: V | null; canUndo: boolean; canRedo: boolean; save: SaveState }
/** What a save sends: the labels, what the server had before (``null``: unknown) and the status to set with them. */
export interface Sent<V> { item: Item; frame?: number; value: V; stored: V | null; status?: ItemStatus }

export interface EditingIo<V> {
  send: (job: Sent<V>) => Promise<Item>;
  /** Load the open labels again: somebody else's were taken. Resolves when they are open. */
  reload: () => Promise<unknown>;
  /** Only where a status is not stored with the labels. */
  setStatus?: (item: Item, status: ItemStatus) => Promise<unknown>;
  saved?: (item: Item, frame?: number) => void;
  failed?: (message: string) => void;
  delay: number; // from the last edit to the save, ms
  limit: number; // steps that can be undone
}

const same = (a: { item: Item; frame?: number } | null, id: number, frame?: number) => a?.item.id === id && a.frame === frame;
const text = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The labels being edited, from loading to the last save. No edit is lost: saves run one at a time and in order, an edit made
 * during a save goes with the next one, and what could not be saved waits, also while something else is open. */
export class Editing<V> {
  state: EditingState<V> = { item: null, value: null, canUndo: false, canRedo: false, save: "saved" };
  onChange: (s: EditingState<V>) => void = () => {};
  io: EditingIo<V>;
  private doc: Doc<V> | null = null;
  private unsaved = new Set<Doc<V>>();
  private queue: Promise<unknown> = Promise.resolve();
  private timer: ReturnType<typeof setTimeout> | undefined;
  private group: unknown;
  constructor(io: EditingIo<V>) { this.io = io; }

  /** Show the labels of an item (or frame); ``value`` null while they load. Edits of it that still wait to be saved win.
   * ``version`` is what the server answered with them: give it (also undefined) whenever they come from the server. */
  open(d: { item: Item; frame?: number; value: V | null; version?: string }): void {
    const mine = this.waiting(d.item.id, d.frame);
    if (!mine && "version" in d) adopt(d.item.id, d.version, d.frame);
    const left = this.doc && !same(this.doc, d.item.id, d.frame) && this.unsaved.size > 0;
    if (mine) mine.item = d.item;
    this.doc = mine ?? { item: d.item, frame: d.frame, hist: initHistory<V | null>(d.value), stored: d.value };
    this.group = undefined;
    this.show(this.state.save === "saving" ? "saving" : this.settled());
    if (left) void this.flush();
  }
  /** Whether these labels are open and still the ones to edit. */
  holds(id: number, frame?: number): boolean { return same(this.doc, id, frame) && !this.doc!.superseded; }
  /** Whether edits of them are not saved yet. */
  isWaiting(id: number, frame?: number): boolean { return !!this.waiting(id, frame); }
  /** Whether closing the page would lose something. */
  get losable(): boolean { return this.unsaved.size > 0; }
  /** Resolves when the saves asked for so far are over. */
  idle(): Promise<unknown> { return this.queue; }

  /** Replace the labels. Edits with the same ``group``, such as the moves of one drag, are one step to undo. */
  edit(next: V, group?: unknown): void {
    if (!this.doc || this.doc.hist.present === null) return;
    const h = this.doc.hist, on = group !== undefined && group === this.group;
    this.group = group;
    this.put(on ? { ...h, present: next } : commit(h, next, this.io.limit));
  }
  undo(): void { this.group = undefined; if (this.doc) this.put(undo(this.doc.hist)); }
  redo(): void { this.group = undefined; if (this.doc) this.put(redo(this.doc.hist)); }
  /** Save the labels as they are, though nothing changed. */
  touch(): void { if (this.doc && this.doc.hist.present !== null) this.wait(this.doc); }
  /** Forget what waits to be saved of the open labels. */
  discard(): void { if (this.doc) this.unsaved.delete(this.doc); this.show(this.settled()); }

  /** Save everything that waits; ``status`` also sets the status of the open item. ``false``: labels of the open item are not
   * stored, or somebody else's were taken instead: stay. */
  flush(status?: ItemStatus): Promise<boolean> {
    clearTimeout(this.timer);
    const asked = this.doc;
    const run = () => this.save(asked, status);
    const p = this.queue.then(run, run);
    this.queue = p;
    return p;
  }

  private waiting(id: number, frame?: number) { return [...this.unsaved].find((d) => same(d, id, frame)); }
  private settled(): SaveState { return !this.unsaved.size ? "saved" : this.state.save === "error" ? "error" : "dirty"; }
  private show(save: SaveState) {
    const d = this.doc;
    this.state = { item: d?.item ?? null, frame: d?.frame, value: d?.hist.present ?? null, canUndo: !!d?.hist.past.length, canRedo: !!d?.hist.future.length, save };
    this.onChange(this.state);
  }
  private put(hist: History<V | null>) {
    if (hist === this.doc!.hist) return;
    this.doc!.hist = hist;
    this.wait(this.doc!);
  }
  private wait(d: Doc<V>) {
    if (d.superseded) return;
    d.status = undefined;
    this.unsaved.add(d);
    this.show("dirty");
    clearTimeout(this.timer);
    this.timer = setTimeout(() => void this.flush(), this.io.delay);
  }

  private async save(asked: Doc<V> | null, status?: ItemStatus): Promise<boolean> {
    // asked for before somebody else's labels were taken: they are on the screen now, and nobody finished those
    if (asked?.superseded && this.doc && same(asked, this.doc.item.id, this.doc.frame)) return false;
    const { setStatus } = this.io;
    const jobs = new Set(this.unsaved);
    if (status && !setStatus && asked) jobs.add(asked);
    let stored = true, failed = false;
    if (jobs.size) this.show("saving");
    for (const d of jobs) {
      const value = d.hist.present;
      if (value === null) continue;
      const st = (d === asked && !setStatus ? status : undefined) ?? d.status;
      try {
        d.item = await this.io.send({ item: d.item, frame: d.frame, value, stored: d.stored, status: st });
        d.stored = value;
        d.status = undefined;
        if (d.hist.present === value) this.unsaved.delete(d); // else it was edited meanwhile
        if (this.doc && this.doc !== d && this.doc.item.id === d.item.id) this.doc.item = d.item; // another frame of the video
        this.io.saved?.(d.item, d.frame);
      } catch (e) {
        if (asked?.item.id === d.item.id) stored = false;
        if (e instanceof Superseded) {
          d.superseded = true;
          this.unsaved.delete(d); // edits made since were made on the old labels too
          if (this.doc === d) await loadTheirs(this.io.reload);
          continue;
        }
        d.stored = null;
        if (d !== this.doc && (e as { status?: number }).status === 404) this.unsaved.delete(d); // it is gone, and nobody looks at it
        else { d.status = st; this.unsaved.add(d); failed = true; }
        this.io.failed?.(text(e));
      }
    }
    if (jobs.size) this.show(failed ? "error" : this.unsaved.size ? "dirty" : "saved");
    if (status && setStatus && asked && stored) {
      try { await setStatus(asked.item, status); } catch (e) { this.io.failed?.(text(e)); return false; }
      if (this.doc?.item.id === asked.item.id) { this.doc.item = { ...this.doc.item, status }; this.show(this.state.save); }
    }
    return stored;
  }
}

export interface UseEditing<V> extends EditingState<V> {
  /** The same object on every render. */
  session: Editing<V>;
  message: string;
  setMessage: (m: string) => void;
  /** Save, then open another item; with a status, set it first. Without an item to go to it says that this was the last one. */
  go: (target: number | null | undefined, status?: ItemStatus) => Promise<void>;
  /** Changes when the labels have to be opened again although the query answered the same. */
  again: number;
}

/** The :class:`Editing` of a page: saves when the page is left and warns before the tab closes with unsaved labels. */
export function useEditing<V>(walk: string | undefined, { refetch, ...io }: Omit<EditingIo<V>, "reload" | "failed"> & { refetch: () => Promise<unknown> }): UseEditing<V> {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [message, setMessage] = useState("");
  const [again, setAgain] = useState(0);
  const now: EditingIo<V> = {
    ...io, failed: setMessage,
    reload: async () => { await refetch(); flushSync(() => setAgain((n) => n + 1)); },
    saved: (item, frame) => {
      void qc.invalidateQueries({ queryKey: ["ann", "items"] });
      void qc.invalidateQueries({ queryKey: ["ann", "dataset"] });
      io.saved?.(item, frame);
    },
  };
  const [session] = useState(() => new Editing<V>(now));
  session.io = now;
  const [state, setState] = useState(session.state);
  session.onChange = setState;
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (session.losable) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => { window.removeEventListener("beforeunload", warn); void session.flush(); };
  }, [session]);
  const words = useRef({ t, walk });
  words.current = { t, walk };
  const go = useCallback(async (target: number | null | undefined, status?: ItemStatus) => {
    if (status && session.state.value === null && !session.io.setStatus) return; // still loading: the status would not be set
    if (!(await session.flush(status))) return;
    if (target != null) navigate(`/annotate/${target}${words.current.walk ? `?${words.current.walk}` : ""}`);
    else if (status) setMessage(words.current.t("annotate.end"));
  }, [session, navigate]);
  return { ...state, session, message, setMessage, go, again };
}
