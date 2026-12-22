import type { TFunction } from "i18next";

export function fmtParams(n: number | null | undefined): string {
  if (n == null) return "—";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

export function fmtBytes(n: number | null | undefined): string {
  if (n == null) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${n.toFixed(i >= 3 ? 0 : 1)} ${units[i]}`;
}

export function fmtDuration(seconds: number, t: TFunction): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return t("time.s", { n: s });
  const m = Math.round(s / 60); // rounded first: 7199 s is 2 h 0 m, not 1 h 60 m
  if (m < 60) return t("time.m", { n: m });
  if (s < 86400) return `${t("time.h", { n: Math.floor(m / 60) })} ${t("time.m", { n: m % 60 })}`;
  return t("time.d", { n: (s / 86400).toFixed(1) });
}

export function fmtTime(epoch: number | null | undefined, lang: string): string {
  if (!epoch) return "—";
  return new Date(epoch * 1000).toLocaleString(lang, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** Seconds left from elapsed time and progress in [0, 1]; null when it cannot be estimated. */
export function eta(startedAt: number | null, progress: number | undefined, now = Date.now() / 1000): number | null {
  if (!startedAt || !progress || progress <= 0.002 || progress >= 1) return null;
  const elapsed = now - startedAt;
  return (elapsed / progress) * (1 - progress);
}
