// One WebSocket per tab: job changes update the query cache, watched jobs stream metric points.
import type { QueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { create } from "zustand";

import type { Gpu, Job, MetricPoint } from "./api";

type MetricListener = (points: MetricPoint[], last: number) => void;

interface LiveState {
  connected: boolean;
  gpus: Gpu[] | null;
  jobs: Record<number, Job>;
}

export const useLive = create<LiveState>(() => ({ connected: false, gpus: null, jobs: {} }));

const listeners = new Map<number, Set<MetricListener>>();
const after = new Map<number, number>();
let socket: WebSocket | null = null;

function sendWatch() {
  if (socket?.readyState !== WebSocket.OPEN) return;
  const watch = Object.fromEntries([...listeners.keys()].map((id) => [id, after.get(id) ?? 0]));
  socket.send(JSON.stringify({ watch }));
}

/** Receive new metric points of a job; `from` is the last metric id already loaded over HTTP. */
export function watchMetrics(jobId: number, from: number, fn: MetricListener): () => void {
  after.set(jobId, Math.max(after.get(jobId) ?? 0, from));
  let set = listeners.get(jobId);
  if (!set) listeners.set(jobId, (set = new Set()));
  set.add(fn);
  sendWatch();
  return () => {
    set!.delete(fn);
    if (!set!.size) {
      listeners.delete(jobId);
      sendWatch();
    }
  };
}

export function connectLive(queryClient: QueryClient): () => void {
  let closed = false;
  let retry = 1000;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const open = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/api/ws`);
    socket = ws;
    ws.onopen = () => {
      retry = 1000;
      useLive.setState({ connected: true });
      sendWatch();
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "jobs") {
        const changed = msg.jobs as Job[];
        useLive.setState((s) => ({ jobs: { ...s.jobs, ...Object.fromEntries(changed.map((j) => [j.id, j])) } }));
        for (const j of changed) {
          const before = queryClient.getQueryData<Job>(["job", j.id]);
          if (!before) continue;
          queryClient.setQueryData<Job>(["job", j.id], { ...before, ...j });
          // the files a job wrote are not part of this message
          if (before.status !== j.status) void queryClient.invalidateQueries({ queryKey: ["job", j.id] });
        }
        void queryClient.invalidateQueries({ queryKey: ["jobs"] });
        void queryClient.invalidateQueries({ queryKey: ["action-runs"] }); // also those another tab or a terminal started
      } else if (msg.type === "metrics") {
        const id = msg.job_id as number;
        if (msg.last <= (after.get(id) ?? 0)) return;
        after.set(id, msg.last);
        listeners.get(id)?.forEach((fn) => fn(msg.points as MetricPoint[], msg.last));
      } else if (msg.type === "gpus") {
        useLive.setState({ gpus: msg.gpus });
      }
    };
    ws.onclose = () => {
      if (socket === ws) { // else a newer connection already took over
        socket = null;
        useLive.setState({ connected: false });
      }
      if (!closed) {
        timer = setTimeout(open, retry);
        retry = Math.min(retry * 2, 15000);
      }
    };
  };
  open();
  return () => {
    closed = true;
    clearTimeout(timer);
    socket?.close();
  };
}

export function useLiveConnection(queryClient: QueryClient) {
  useEffect(() => connectLive(queryClient), [queryClient]);
}
