import { useEffect, useState } from "react";

import { api, type MetricPoint } from "./api";
import { watchMetrics } from "./live";

/** Every point logged so far: the server answers in pages (in logging order), so follow the cursor. */
/** Every metric point of a job, paging through the API. */
export async function loadAll(jobId: number, cancelled: () => boolean): Promise<{ points: MetricPoint[]; last: number }> {
  let points: MetricPoint[] = [];
  let last = 0;
  for (;;) {
    const res = await api.metrics(jobId, last);
    points = points.concat(res.points);
    if (!res.points.length || res.last === last || cancelled()) return { points, last };
    last = res.last;
  }
}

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
    loadAll(jobId, () => cancelled).then(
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

/** Group points into chart series: one per (phase, name), [step, value] pairs sorted by step. Points
 * arrive in logging order and a resumed run logs the steps after its checkpoint again: the newest wins. */
export function seriesOf(points: MetricPoint[], name: string, label?: string) {
  const byStep = new Map<string, Map<number, number>>();
  for (const p of points) {
    if (p.name !== name) continue;
    if (!byStep.has(p.phase)) byStep.set(p.phase, new Map());
    byStep.get(p.phase)!.set(p.step, p.value);
  }
  const byPhase = new Map<string, [number, number][]>(
    [...byStep.entries()].map(([phase, m]) => [phase, [...m.entries()].sort((a, b) => a[0] - b[0])]),
  );
  return [...byPhase.entries()].map(([phase, data]) => ({ name: label ?? (byPhase.size > 1 ? `${name} (${phase})` : name), data }));
}

export const HIDDEN_METRICS = new Set(["epoch", "progress"]);
