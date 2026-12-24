import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { setLang } from "../i18n";
import { NewJobDialog } from "./NewJobDialog";
import { readTerms, writeTerms } from "./OwnTerms";

const fn = (name: string, likely = true, collects = false) => ({ name, line: 1, args: ["out", "labels"], doc: "", likely, collects });
const recipe = (over: object = {}) => ({ id: "builtin/recipes/r.yaml", name: "r", task: "classify", own: [], ...over });
let sent: { url: string; body: Record<string, unknown> }[];
let trials: object[];

function open(recipes: object[]) {
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    if (body) sent.push({ url, body });
    const out = url === "/api/recipes" ? recipes
      : url === "/api/modules" ? { enabled: true, sources: [{ name: "m", path: "/m.py", stamp: "", components: [], problems: [], experiments: [], functions: [fn("m.dice"), fn("m.helper", false), fn("m.Count", true, true)] }] }
        : url === "/api/system" ? { scheduler: { gpus: [] } }
          : url === "/api/try" ? { steps: [], notes: [], losses: {}, metrics: {}, problems: [], ok: true, ...trials.shift() }
            : { id: 7, jobs: [{ id: 7 }] };
    return new Response(JSON.stringify(out), { headers: { "content-type": "application/json" } });
  }));
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><NewJobDialog open onOpenChange={() => {}} /></MemoryRouter></QueryClientProvider>);
}
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const jobs = () => sent.filter((s) => s.url === "/api/jobs").map((s) => s.body.overrides);

beforeEach(() => { setLang("en"); sent = []; trials = []; });

describe("own losses and metrics of a training", () => {
  it("reads and writes the sections of a recipe", () => {
    const given = ["criterion", { type: "m.dice", weight: 0.5, args: { gamma: 2, kind: "a" }, node: "neck" }];
    expect(writeTerms("losses", readTerms(given)!)).toBe('losses=[{type: criterion}, {type: m.dice, weight: 0.5, args: {gamma: 2, kind: "a"}, node: "neck"}]');
    expect(writeTerms("metrics", readTerms([{ type: "m.f", better: "lower" }])!)).toBe("metrics=[{type: m.f, better: lower}]");
    expect(writeTerms("losses", [])).toBe("losses=null");
    expect(readTerms(undefined)).toBeNull();
  });

  it("tries own code before queueing, and queues a failing one only when asked again", async () => {
    trials = [{ ok: false, problems: [{ message: "gives no gradient", file: "/m.py", line: 3, component: "" }] }, { ok: true }];
    open([recipe()]);
    fireEvent.click(await screen.findByRole("button", { name: "+ Add a loss of my own" }));
    expect((screen.getByLabelText("Function 1") as HTMLSelectElement).value).toBe("criterion");
    expect([...(screen.getByLabelText("Function 2") as HTMLSelectElement).options].map((o) => o.value)).toEqual(["criterion", "m.dice", "m.helper"]);
    fireEvent.change(screen.getByLabelText("Weight 2"), { target: { value: "0.5" } });
    press("Queue");
    expect(await screen.findByText(/m\.py:3 gives no gradient/)).toBeTruthy();
    expect(jobs()).toEqual([]);
    expect(sent[0].body.overrides).toEqual(["losses=[{type: criterion}, {type: m.dice, weight: 0.5}]"]);
    press("Queue it anyway");
    await waitFor(() => expect(jobs()).toEqual([["losses=[{type: criterion}, {type: m.dice, weight: 0.5}]"]]));
    fireEvent.change(screen.getByLabelText("Weight 2"), { target: { value: "0.1" } }); // another training: tried again
    press("Queue");
    await waitFor(() => expect(jobs().length).toBe(2));
    expect(sent.filter((s) => s.url === "/api/try").length).toBe(2);
  });

  it("leaves a recipe without own code alone, and hides the sections of an experiment", async () => {
    open([recipe({ id: "builtin/recipes/plain.yaml", name: "plain" }), recipe({ id: "user/recipes/e.yaml", name: "e", task: "own", experiment: "m.E", own: ["m.E"] })]);
    await screen.findByText("Additional metrics");
    press("Queue");
    await waitFor(() => expect(jobs()).toEqual([[]]));
    expect(sent.some((s) => s.url === "/api/try")).toBe(false);
    fireEvent.change(screen.getByLabelText("Recipe"), { target: { value: "user/recipes/e.yaml" } });
    expect(screen.queryByText("Additional metrics")).toBeNull();
    press("Queue");
    await waitFor(() => expect(jobs().length).toBe(2));
    expect(sent.filter((s) => s.url === "/api/try").length).toBe(1);
  });
});
