import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useLocation, useNavigate } from "react-router-dom";
import { create } from "zustand";

import { Button } from "./ui";

/** localStorage key: set once the tour was finished or skipped, so it never starts by itself again. */
export const TOUR_KEY = "cvlib.tour.done";

/** Each step points at an element marked with data-tour="<target>"; steps without one, or whose
 * element is not on the page, are centred. */
export const TOUR_STEPS: { id: string; target?: string }[] = [
  { id: "welcome" },
  { id: "quick", target: "quick" },
  { id: "bench", target: "bench" },
  { id: "queue", target: "queue" },
  { id: "data", target: "nav-data" },
  { id: "models", target: "nav-models" },
  { id: "experiments", target: "nav-experiments" },
  { id: "palette", target: "palette" },
  { id: "settings", target: "nav-settings" },
  { id: "done", target: "steps" },
];

function tourDone(): boolean {
  try {
    return localStorage.getItem(TOUR_KEY) === "1";
  } catch {
    return true;
  }
}

function markDone() {
  try {
    localStorage.setItem(TOUR_KEY, "1");
  } catch {
    // private mode: the tour just shows again next time
  }
}

export const useTour = create<{ step: number | null; start: () => void; go: (step: number) => void; end: () => void }>((set) => ({
  step: null,
  start: () => set({ step: 0 }),
  go: (step) => set({ step }),
  end: () => {
    markDone();
    set({ step: null });
  },
}));

interface Box { top: number; left: number; width: number; height: number }

function findTarget(target: string | undefined): Box | null {
  if (!target) return null;
  const el = document.querySelector<HTMLElement>(`[data-tour="${target}"]`);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  if (r.width === 0 || r.height === 0) return null; // hidden, e.g. the side rail on a phone
  return { top: r.top, left: r.left, width: r.width, height: r.height };
}

const sameBox = (a: Box, b: Box) =>
  Math.abs(a.top - b.top) < 0.5 && Math.abs(a.left - b.left) < 0.5 && Math.abs(a.width - b.width) < 0.5 && Math.abs(a.height - b.height) < 0.5;

const PAD = 6;
const CARD_W = 340;

/** Put the card to the right of tall narrow targets (the rail), else below or above. */
function place(box: Box | null, cardH: number): { top: number; left: number } {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(v, hi));
  if (!box) return { top: clamp((vh - cardH) / 2, 12, vh), left: clamp((vw - CARD_W) / 2, 12, vw) };
  const maxLeft = vw - CARD_W - 12;
  const maxTop = Math.max(12, vh - cardH - 12);
  if (box.width < 120 && box.left + box.width + CARD_W + 24 < vw) {
    return { top: clamp(box.top - 8, 12, maxTop), left: box.left + box.width + PAD + 12 };
  }
  const below = box.top + box.height + PAD + 12;
  const top = below + cardH < vh ? below : box.top - PAD - 12 - cardH;
  return { top: clamp(top, 12, maxTop), left: clamp(box.left, 12, maxLeft) };
}

/** Starts the tour on the first visit (desktop only: phones just monitor) and draws it while it runs. */
export function Tour({ auto = true }: { auto?: boolean }) {
  const { t } = useTranslation();
  const { step, start, go, end } = useTour();
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const [box, setBox] = useState<Box | null>(null);
  const [cardH, setCardH] = useState(200);
  const card = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const wide = typeof window.matchMedia !== "function" || window.matchMedia("(min-width: 768px)").matches;
    if (auto && wide && pathname === "/" && !tourDone() && useTour.getState().step === null) start();
  }, [auto, start, pathname]);

  // the steps point at the overview page
  useEffect(() => {
    if (step !== null && pathname !== "/") navigate("/");
  }, [step, pathname, navigate]);

  const current = step === null ? null : TOUR_STEPS[step];
  // keep the old object when nothing moved, so an unchanged target does not re-render the tour
  const measure = useCallback(() => setBox((old) => {
    const b = findTarget(current?.target);
    return b && old && sameBox(b, old) ? old : b;
  }), [current]);

  useLayoutEffect(() => {
    if (!current) return;
    const el = current.target ? document.querySelector(`[data-tour="${current.target}"]`) : null;
    el?.scrollIntoView?.({ block: "nearest" });
    measure();
    // the target can appear or change size after the step starts (the overview cards load their
    // data, the page lays out after navigating), so keep looking while the step is shown
    const timer = window.setInterval(measure, 250);
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", measure, true);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", measure, true);
    };
  }, [current, measure, pathname]);

  useLayoutEffect(() => {
    if (card.current) setCardH(card.current.offsetHeight);
  }, [step, box]);

  // focus the card once per step, not on every scroll or resize
  useEffect(() => {
    if (step !== null) card.current?.focus();
  }, [step]);

  const last = TOUR_STEPS.length - 1;
  const next = useCallback(() => (step === null ? undefined : step >= last ? end() : go(step + 1)), [step, last, end, go]);
  const back = useCallback(() => (step ? go(step - 1) : undefined), [step, go]);

  useEffect(() => {
    if (step === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") { e.preventDefault(); end(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); next(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); back(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step, next, back, end]);

  if (step === null || !current) return null;
  const pos = place(box, cardH);
  const id = current.id;
  return (
    <div className="fixed inset-0 z-40" data-testid="tour">
      {box ? (
        <div
          aria-hidden
          className="pointer-events-none fixed rounded-[12px] border-2 border-accent transition-all duration-200"
          style={{ top: box.top - PAD, left: box.left - PAD, width: box.width + PAD * 2, height: box.height + PAD * 2, boxShadow: "0 0 0 9999px rgba(0,0,0,0.6)" }}
        />
      ) : (
        <div aria-hidden className="fixed inset-0 bg-black/60" />
      )}
      <div
        ref={card}
        role="dialog"
        aria-modal="true"
        aria-labelledby="tour-title"
        aria-describedby="tour-body"
        tabIndex={-1}
        className="fixed flex flex-col gap-3 rounded-[14px] border border-line bg-panel p-5 shadow-2xl"
        style={{ outline: "none", top: pos.top, left: pos.left, width: `min(${CARD_W}px, calc(100vw - 24px))` }}
      >
        <div className="flex items-baseline gap-2">
          <h2 id="tour-title" className="m-0 text-base font-bold">{t(`tour.${id}_title`)}</h2>
          {step > 0 && step < last && <span className="num ml-auto text-xs text-muted">{t("tour.progress", { n: step, total: last - 1 })}</span>}
        </div>
        <p id="tour-body" className="m-0 text-sm leading-relaxed text-muted">{t(`tour.${id}_body`)}</p>
        <div className="mt-1 flex items-center gap-2">
          {step < last && (
            <Button variant="ghost" onClick={end}>{t("tour.skip")}</Button>
          )}
          <div className="flex-1" />
          {step > 0 && (
            <Button variant="outline" onClick={back}>{t("tour.back")}</Button>
          )}
          <Button variant="primary" onClick={next}>
            {step === 0 ? t("tour.start") : step === last ? t("tour.finish") : t("tour.next")}
          </Button>
        </div>
      </div>
    </div>
  );
}
