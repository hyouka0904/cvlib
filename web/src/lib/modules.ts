// The user's own modules (cvlib.custom) together with the built-in components.
import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";

import { api, type Component } from "./api";

/** Own files are read again when the window gets the focus back, e.g. after editing one in another program. */
export function useModules() {
  return useQuery({ queryKey: ["modules"], queryFn: api.modules, staleTime: 5000, refetchOnWindowFocus: "always", retry: false });
}

export function useAllComponents() {
  const builtin = useQuery({ queryKey: ["components"], queryFn: api.components, staleTime: Infinity });
  const own = useModules();
  const all = useMemo<Component[]>(() => [...(builtin.data ?? []), ...(own.data?.sources ?? []).flatMap((s) => s.components)], [builtin.data, own.data]);
  // changes when a file does: what was checked with the old code is checked again
  const stamp = (own.data?.sources ?? []).map((s) => `${s.name}:${s.stamp}`).join();
  return { builtin, own, all, stamp };
}

/** ``blocks.sub.Gate`` -> ``Gate``. */
export const shortName = (type: string) => type.split(".").at(-1)!;
