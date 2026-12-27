import { useCallback, useRef } from "react";

/** The same function on every render that calls the newest ``fn``: a memoised child is not drawn again for a new handler. */
export function useStable<A extends unknown[], R>(fn: (...args: A) => R): (...args: A) => R {
  const now = useRef(fn);
  now.current = fn;
  return useCallback((...args: A) => now.current(...args), []);
}
