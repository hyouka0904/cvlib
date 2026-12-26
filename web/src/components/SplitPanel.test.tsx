import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import "../i18n";
import type { GroupBy } from "../lib/annotate";
import { SplitCard, SplitFields } from "./SplitPanel";

let posts: unknown[];
let groups = 6;
beforeEach(() => {
  posts = [];
  groups = 6;
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") posts.push(JSON.parse(String(init.body)));
    const body = init?.method === "POST" ? { changed: 2 } : url.includes("/items") ? { items: [{ id: 1 }, { id: 2 }], next: null }
      : { train: 0, val: 0, test: 3, auto: 27, groups: url.includes("by=name") ? groups : 30, largest: url.includes("by=name") ? [{ name: "cam1", items: 5 }] : [] };
    return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
  }));
});
afterEach(() => vi.unstubAllGlobals());

const show = (ui: React.ReactElement) => render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>{ui}</QueryClientProvider>);

it("fixes the items of a name for one part, and as a group", async () => {
  show(<SplitCard id={3} />);
  expect(await screen.findByTestId("split")).toHaveTextContent("Test3Automatic27");
  fireEvent.click(screen.getByRole("button", { name: "Change…" }));
  fireEvent.change(await screen.findByLabelText("Items whose name contains"), { target: { value: "cam3" } });
  await screen.findByText("2 items");
  fireEvent.click(screen.getByRole("button", { name: "Apply" }));
  await waitFor(() => expect(posts).toEqual([{ q: "cam3", split: "test" }]));
  expect(await screen.findByRole("status")).toHaveTextContent("Changed 2 items.");
  fireEvent.change(screen.getByLabelText("Part"), { target: { value: "keep" } });
  expect(screen.getByRole("button", { name: "Apply" })).toBeDisabled(); // nothing to change
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.change(screen.getByLabelText("Name of the group"), { target: { value: "room" } });
  fireEvent.click(screen.getByRole("button", { name: "Apply" }));
  await waitFor(() => expect(posts[1]).toEqual({ q: "cam3", group: "room" }));
});

function Fields() {
  const [by, setBy] = useState<GroupBy>("");
  const [test, setTest] = useState(0);
  return <SplitFields id={3} val={0.2} onVal={() => undefined} test={test} onTest={setTest} by={by} onBy={setBy} />;
}

it("says which groups stay together, and when nothing can be held out", async () => {
  show(<Fields />);
  expect(await screen.findByTestId("fixed")).toHaveTextContent("3 for the test");
  fireEvent.change(screen.getByLabelText(/Held out for the test/), { target: { value: "0.1" } });
  expect(screen.getByLabelText("Held out for the test 10%")).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Keep together"), { target: { value: "name" } });
  expect(await screen.findByTestId("groups")).toHaveTextContent("Makes 6 groups of 30 items. Largest: cam1 (5)");
});

it("warns about a single group", async () => {
  groups = 1;
  show(<Fields />);
  fireEvent.change(screen.getByLabelText("Keep together"), { target: { value: "name" } });
  expect(await screen.findByTestId("groups")).toHaveTextContent("nothing can be held out");
});
