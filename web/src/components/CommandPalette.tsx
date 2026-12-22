import * as Dialog from "@radix-ui/react-dialog";
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";
import { create } from "zustand";

import { setLang } from "../i18n";
import { api } from "../lib/api";
import { useTheme } from "../lib/theme";
import { NAV } from "./nav";
import { useTour } from "./Tour";

export const usePalette = create<{ open: boolean; setOpen: (o: boolean) => void }>((set) => ({ open: false, setOpen: (open) => set({ open }) }));

export interface PaletteItem { id: string; group: string; label: string; hint?: string; run: () => void }
type Item = PaletteItem;

/** Commands that the current page adds to the palette (rare actions live here instead of on screen). */
const usePageItems = create<{ items: Record<string, Item[]>; set: (key: string, items: Item[] | null) => void }>((set) => ({
  items: {},
  set: (key, items) => set((s) => {
    const next = { ...s.items };
    if (items) next[key] = items;
    else delete next[key];
    return { items: next };
  }),
}));

/** Offer ``items`` in the palette while the page is shown. A command always runs the version of the page's last
 * render, so ``items`` needs no memo; the palette itself only updates when what it lists changes. */
export function usePageCommands(key: string, items: Item[]) {
  const set = usePageItems((s) => s.set);
  const latest = useRef(items);
  latest.current = items;
  const listed = JSON.stringify(items.map((c) => [c.id, c.group, c.label, c.hint]));
  useEffect(() => {
    set(key, latest.current.map((c) => ({ ...c, run: () => latest.current.find((x) => x.id === c.id)?.run() })));
  }, [key, listed, set]);
  useEffect(() => () => set(key, null), [key, set]);
}

export function CommandPalette() {
  const { t, i18n } = useTranslation();
  const { open, setOpen } = usePalette();
  const navigate = useNavigate();
  const toggleTheme = useTheme((s) => s.toggle);
  const startTour = useTour((s) => s.start);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const recipes = useQuery({ queryKey: ["recipes"], queryFn: api.recipes, enabled: open });
  const jobs = useQuery({ queryKey: ["jobs", "palette"], queryFn: () => api.jobs({ limit: 30 }), enabled: open });
  const pageItems = usePageItems((s) => s.items);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (useTour.getState().step !== null) return; // the palette would open underneath the tour
        setOpen(!usePalette.getState().open);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setOpen]);

  const items = useMemo<Item[]>(() => {
    const go = (to: string) => () => navigate(to);
    const all: Item[] = [
      ...Object.values(pageItems).flat(),
      ...NAV.map((n) => ({ id: `nav:${n.to}`, group: t("palette.pages"), label: t(`nav.${n.key}`), run: go(n.to) })),
      { id: "nav:/settings", group: t("palette.pages"), label: t("nav.settings"), run: go("/settings") },
      { id: "act:theme", group: t("palette.actions"), label: t("palette.theme"), run: toggleTheme },
      { id: "act:tour", group: t("palette.actions"), label: t("palette.tour"), run: startTour },
      { id: "act:lang", group: t("palette.actions"), label: t("palette.lang"), run: () => setLang(i18n.language === "en" ? "zh-TW" : "en") },
      ...(jobs.data?.jobs ?? []).map((j) => ({ id: `job:${j.id}`, group: t("palette.jobs"), label: `#${j.id} ${j.name}`, hint: t(`status.${j.status}`), run: go(`/experiments/${j.id}`) })),
      ...(recipes.data ?? []).map((r) => ({ id: `rec:${r.id}`, group: t("palette.recipes"), label: r.name, hint: r.id.split("/")[0], run: go(`/experiments?new=${encodeURIComponent(r.id)}`) })),
    ];
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    return all.filter((it) => words.every((w) => `${it.label} ${it.group} ${it.hint ?? ""}`.toLowerCase().includes(w))).slice(0, 60);
  }, [q, t, i18n.language, jobs.data, recipes.data, navigate, toggleTheme, startTour, pageItems]);

  useEffect(() => setSel(0), [q, open]);

  const choose = (it: Item | undefined) => {
    if (!it) return;
    setOpen(false);
    setQ("");
    it.run();
  };

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-20 bg-black/50" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-[12vh] left-1/2 z-30 w-[min(640px,calc(100vw-24px))] -translate-x-1/2 overflow-hidden rounded-[14px] border border-line bg-panel shadow-2xl"
        >
          <Dialog.Title className="sr-only">{t("palette.placeholder")}</Dialog.Title>
          <input
            autoFocus
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") { e.preventDefault(); setSel((s) => Math.min(s + 1, items.length - 1)); }
              if (e.key === "ArrowUp") { e.preventDefault(); setSel((s) => Math.max(s - 1, 0)); }
              if (e.key === "Enter") choose(items[sel]);
            }}
            placeholder={t("palette.placeholder")}
            aria-label={t("palette.placeholder")}
            className="h-14 w-full border-b border-line bg-transparent px-5 text-[15px] text-text outline-none placeholder:text-muted"
          />
          <ul role="listbox" className="m-0 max-h-[50vh] list-none overflow-y-auto p-2">
            {items.length === 0 && <li className="px-3 py-6 text-center text-sm text-muted">{t("palette.empty")}</li>}
            {items.map((it, i) => (
              <li key={it.id} role="option" aria-selected={i === sel}>
                <button
                  type="button"
                  onMouseEnter={() => setSel(i)}
                  onClick={() => choose(it)}
                  className={clsx("flex min-h-11 w-full items-center gap-3 rounded-lg px-3 text-left text-sm", i === sel ? "bg-hover text-text" : "text-text")}
                >
                  <span className="w-24 shrink-0 truncate text-xs text-muted">{it.group}</span>
                  <span className="flex-1 truncate">{it.label}</span>
                  {it.hint && <span className="text-xs text-muted">{it.hint}</span>}
                </button>
              </li>
            ))}
          </ul>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
