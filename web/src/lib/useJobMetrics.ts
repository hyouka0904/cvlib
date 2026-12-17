import { useEffect, useState } from "react";

import { api, type MetricPoint } from "./api";
import { watchMetrics } from "./live";

/** All metric points of a job: loaded once over HTTP, then streamed over the WebSocket. */
export function useJobMetrics(jobId: number | null, live = true) {
  const [points, setPoints] = useState<MetricPoint[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    if (jobId == null) return;
    let stop: (() => void) | undefined;
    let cancelled = false;
    setPoints([]);
    setLoading(true);
    api.metrics(jobId).then(
      (res) => {
        if (cancelled) return;
        setPoints(res.points);
        setLoading(false);
        if (live) stop = watchMetrics(jobId, res.last, (p) => setPoints((old) => old.concat(p)));
      },
      (e) => {
        if (!cancelled) {
          setError(e);
          setLoading(false);
        }
      },
    );
    return () => {
      cancelled = true;
      stop?.();
    };
  }, [jobId, live]);

  return { points, loading, error };
}

/** Group points into chart series: one per (phase, name), [step, value] pairs. */
export function seriesOf(points: MetricPoint[], name: string, label?: string) {
  const byPhase = new Map<string, [number, number][]>();
  for (const p of points) {
    if (p.name !== name) continue;
    if (!byPhase.has(p.phase)) byPhase.set(p.phase, []);
    byPhase.get(p.phase)!.push([p.step, p.value]);
  }
  return [...byPhase.entries()].map(([phase, data]) => ({ name: label ?? (byPhase.size > 1 ? `${name} (${phase})` : name), data }));
}

export const HIDDEN_METRICS = new Set(["epoch", "progress"]);
