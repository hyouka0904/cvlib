import clsx from "clsx";
import { Suspense, type ComponentType } from "react";
import { useTranslation } from "react-i18next";
import { NavLink, Outlet, useLocation } from "react-router-dom";

import { useAppWindow } from "../lib/desktop";
import { useLive } from "../lib/live";
import { CommandPalette, usePalette } from "./CommandPalette";
import { ConflictDialog } from "./ConflictDialog";
import { ErrorBoundary } from "./ErrorBoundary";
import { IconSearch, IconSettings, IconSwitch } from "./icons";
import { NAV } from "./nav";
import { Tour } from "./Tour";
import { Loading } from "./ui";


function RailLink({ to, label, Icon, tour }: { to: string; label: string; Icon: ComponentType<{ size?: number }>; tour?: string }) {
  return (
    <NavLink
      to={to}
      data-tour={tour}
      end={to === "/"}
      aria-label={label}
      title={label}
      className={({ isActive }) =>
        clsx("flex h-11 w-11 items-center justify-center rounded-[10px]", isActive ? "bg-hover text-accent" : "text-muted hover:bg-hover hover:text-text")
      }
    >
      <Icon />
    </NavLink>
  );
}

export function Layout({ full = false }: { full?: boolean }) {
  const { t } = useTranslation();
  const open = usePalette((s) => s.setOpen);
  const connected = useLive((s) => s.connected);
  const at = useLocation().pathname;
  const desktop = useAppWindow();
  return (
    <div className="flex min-h-full">
      <nav aria-label={t("nav.main")} className="sticky top-0 hidden h-screen w-[72px] shrink-0 flex-col items-center gap-2 border-r border-hover bg-rail py-[18px] md:flex">
        <div className="num mb-3.5 text-[15px] font-bold text-accent">cv</div>
        {NAV.map((n) => <RailLink key={n.to} to={n.to} label={t(`nav.${n.key}`)} Icon={n.icon} tour={`nav-${n.key}`} />)}
        <div className="flex-1" />
        <button type="button" data-tour="palette" onClick={() => open(true)} aria-label={t("palette.placeholder")} title="Ctrl K" className="flex h-11 w-11 items-center justify-center rounded-[10px] text-muted hover:bg-hover hover:text-text">
          <IconSearch />
        </button>
        {desktop && (
          <button type="button" onClick={() => desktop.home()} aria-label={t("nav.switch")} title={t("nav.switch")} className="flex h-11 w-11 items-center justify-center rounded-[10px] text-muted hover:bg-hover hover:text-text">
            <IconSwitch />
          </button>
        )}
        <RailLink to="/settings" label={t("nav.settings")} Icon={IconSettings} tour="nav-settings" />
      </nav>
      <main className={clsx("min-w-0 flex-1", full ? "relative h-screen overflow-hidden" : "px-4 pt-6 pb-24 md:px-7 md:pb-10")}>
        {!connected && (
          <div role="status" className={clsx("rounded-[10px] bg-gold-soft px-4 py-2 text-sm text-gold", full ? "absolute top-2 left-1/2 z-10 -translate-x-1/2" : "mx-auto mb-4 max-w-[1320px]")}>{t("common.offline")}</div>
        )}
        {full ? <ErrorBoundary at={at}><Suspense fallback={null}><Outlet /></Suspense></ErrorBoundary> : (
          <div className="mx-auto flex max-w-[1320px] flex-col gap-5">
            <ErrorBoundary at={at}><Suspense fallback={<Loading />}><Outlet /></Suspense></ErrorBoundary>
          </div>
        )}
      </main>
      {/* phones: monitoring only, so a short bottom bar */}
      <nav aria-label={t("nav.main")} className="fixed inset-x-0 bottom-0 z-10 flex justify-around border-t border-line bg-rail py-1.5 md:hidden">
        {NAV.filter((n) => n.mobile).map((n) => (
          <NavLink key={n.to} to={n.to} end={n.to === "/"} className={({ isActive }) => clsx("flex min-h-11 min-w-16 flex-col items-center justify-center gap-0.5 rounded-lg text-[11px]", isActive ? "text-accent" : "text-muted")}>
            <n.icon size={20} />
            {t(`nav.${n.key}`)}
          </NavLink>
        ))}
        <NavLink to="/settings" className={({ isActive }) => clsx("flex min-h-11 min-w-16 flex-col items-center justify-center gap-0.5 rounded-lg text-[11px]", isActive ? "text-accent" : "text-muted")}>
          <IconSettings size={20} />
          {t("nav.settings")}
        </NavLink>
      </nav>
      <CommandPalette />
      <ConflictDialog />
      <Tour auto={!full} />
    </div>
  );
}
