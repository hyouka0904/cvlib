import clsx from "clsx";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { useTranslation } from "react-i18next";

import type { JobStatus } from "../lib/api";

export function Card({ title, extra, children, className, tour }: { title?: ReactNode; extra?: ReactNode; children: ReactNode; className?: string; tour?: string }) {
  return (
    <section data-tour={tour} className={clsx("min-w-0 rounded-[14px] border border-line bg-panel p-5", className)}>
      {(title || extra) && (
        <div className="mb-3 flex flex-wrap items-baseline gap-2.5">
          {title && <h2 className="m-0 text-base font-bold">{title}</h2>}
          {extra && <div className="ml-auto flex items-baseline gap-3 text-[13px]">{extra}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

type Variant = "primary" | "outline" | "ghost" | "danger";
export function Button({ variant = "outline", className, ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      type="button"
      {...p}
      className={clsx(
        "inline-flex h-10 items-center justify-center gap-2 rounded-[10px] px-4 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-50",
        variant === "primary" && "bg-accent font-bold text-accent-ink hover:bg-accent-hi",
        variant === "outline" && "border border-accent-line text-accent hover:bg-accent-soft",
        variant === "ghost" && "text-muted hover:bg-hover hover:text-text",
        variant === "danger" && "border border-red/50 text-red hover:bg-red-soft",
        className,
      )}
    />
  );
}

const STATUS_STYLE: Record<JobStatus, string> = {
  running: "bg-accent-soft text-accent",
  pausing: "bg-accent-soft text-accent",
  cancelling: "bg-red-soft text-red",
  queued: "bg-line text-muted",
  paused: "bg-blue-soft text-blue",
  done: "bg-gold-soft text-gold",
  failed: "bg-red-soft text-red",
  cancelled: "bg-line text-muted",
};

export function StatusBadge({ status }: { status: JobStatus }) {
  const { t } = useTranslation();
  return (
    <span className={clsx("inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2 py-0.5 text-xs", STATUS_STYLE[status])}>
      {(status === "running" || status === "pausing") && <span className="h-1.5 w-1.5 rounded-full bg-current" />}
      {t(`status.${status}`)}
    </span>
  );
}

const BAR_COLOR = { accent: "bg-accent", gold: "bg-gold", blue: "bg-blue", red: "bg-red" };

export function Bar({ value, color = "accent", height = 8 }: { value: number; color?: "accent" | "gold" | "blue" | "red"; height?: number }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className="w-full rounded bg-line" style={{ height }} role="presentation">
      <div className={clsx("rounded", BAR_COLOR[color])} style={{ width: `${pct}%`, height }} />
    </div>
  );
}

export function Tag({ children, tone = "muted" }: { children: ReactNode; tone?: "accent" | "gold" | "blue" | "muted" | "red" }) {
  const cls = { accent: "bg-accent-soft text-accent", gold: "bg-gold-soft text-gold", blue: "bg-blue-soft text-blue", muted: "bg-line text-muted", red: "bg-red-soft text-red" }[tone];
  return <span className={clsx("inline-block whitespace-nowrap rounded-md px-[7px] py-[3px] text-[11px]", cls)}>{children}</span>;
}

export const GROUP_TONE: Record<string, "blue" | "accent" | "gold" | "muted"> = { backbone: "blue", neck: "accent", head: "gold" };

export function Loading() {
  const { t } = useTranslation();
  return <div className="py-6 text-sm text-muted">{t("common.loading")}</div>;
}

/** Warnings returned when a job was queued (e.g. instances with a box but no polygon). */
export function WarningList({ items }: { items?: string[] | null }) {
  const { t } = useTranslation();
  if (!items?.length) return null;
  return (
    <div role="status" className="rounded-[10px] border border-gold/40 bg-inner px-4 py-3 text-sm text-gold">
      <div className="mb-1 font-medium">{t("common.warnings")}</div>
      <ul className="m-0 flex list-disc flex-col gap-1 pl-5">{items.map((w) => <li key={w}>{w}</li>)}</ul>
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const { t } = useTranslation();
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-[10px] border border-red/40 bg-red-soft px-4 py-3 text-sm text-red">
      <span>{t("common.error")}: {error instanceof Error ? error.message : String(error)}</span>
      {onRetry && <Button variant="danger" className="h-8" onClick={onRetry}>{t("common.retry")}</Button>}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border-[1.5px] border-dashed border-dash px-4 py-8 text-center text-sm text-muted">{children}</div>;
}

export function Field({ label, hint, htmlFor, children }: { label: string; hint?: ReactNode; htmlFor: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={htmlFor} className="text-[13px] text-muted">{label}</label>
      {children}
      {hint && <span className="text-xs text-muted">{hint}</span>}
    </div>
  );
}

export const compactCls = "h-9 rounded-lg border border-line2 bg-inner px-2.5 text-sm text-text disabled:opacity-40";
export const inputCls = "h-10 w-full rounded-lg border border-line2 bg-inner px-3 text-sm text-text placeholder:text-muted";
export const textareaCls = "min-h-20 w-full rounded-lg border border-line2 bg-inner px-3 py-2 font-mono text-[13px] text-text placeholder:text-muted";

export function PageHeader({ title, subtitle, children }: { title: string; subtitle?: string; children?: ReactNode }) {
  return (
    <header className="flex flex-wrap items-center gap-3">
      <div className="min-w-60 flex-1">
        <h1 className="m-0 text-2xl font-bold">{title}</h1>
        {subtitle && <p className="mt-1 mb-0 text-[13px] text-muted">{subtitle}</p>}
      </div>
      {children}
    </header>
  );
}
