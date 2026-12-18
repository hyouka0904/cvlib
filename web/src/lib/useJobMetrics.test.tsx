import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useJobMetrics } from "./useJobMetrics";

afterEach(() => vi.unstubAllGlobals());

describe("useJobMetrics", () => {
  it("follows the cursor until every page is loaded", async () => {
    const pages: Record<string, unknown> = {
      "0": { names: ["loss"], last: 2, points: [{ step: 1, phase: "train", name: "loss", value: 2 }, { step: 2, phase: "train", name: "loss", value: 1 }] },
      "2": { names: ["loss"], last: 3, points: [{ step: 3, phase: "train", name: "loss", value: 0.5 }] },
      "3": { names: ["loss"], last: 3, points: [] },
    };
    const fetch = vi.fn(async (url: string) => {
      const after = new URL(url, "http://x").searchParams.get("after") ?? "0";
      return new Response(JSON.stringify(pages[after]), { headers: { "content-type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetch);
    const { result } = renderHook(() => useJobMetrics(1, false));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.points.map((p) => p.step)).toEqual([1, 2, 3]);
    expect(fetch).toHaveBeenCalledTimes(3);
  });
});
