import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";

import { AppRoutes } from "../App";
import { setLang } from "../i18n";

const view = (name: string, split: string) => ({ name, split, camera: 0, R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0], center: [0, 0, 0] });
const scene = {
  name: "yard", file: "/h/scenes/yard/scene.json", source: "COLMAP", unit: "", hash: "", notes: ["a note"], mesh: "", train: 2, test: 1, unused: 0, points: 0, radius: 1, center: [0, 0, 0],
  cameras: [{ width: 4, height: 3, fx: 3, fy: 3, cx: 2, cy: 1.5, distorted: false, fisheye: false }],
  views: [view("a.jpg", "test"), view("b.jpg", "train"), view("c.jpg", "train")], snapshots: [{ name: "v1", hash: "x", train: 2, test: 1 }],
};
let calls: { url: string; method: string; body: unknown }[] = [];
let bad: string | null = null;

beforeEach(() => {
  void setLang("en");
  calls = []; bad = null;
  localStorage.setItem("cvlib.tour.done", "1");
  vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input), method = init?.method ?? "GET";
    calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : null });
    const answer = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
    if (url.startsWith("/api/scenes/yard/split") && bad) return answer({ detail: bad }, 422);
    if (url.includes("/check")) return answer({ verdict: "bad", text: "the points do not fit", advice: ["turn the axes"], numbers: {} });
    if (url === "/api/colmap") return answer({ available: false, how: "apt install colmap" });
    if (url === "/api/scenes" && method === "GET") return answer([]);
    if (url.startsWith("/api/scenes")) return answer(scene);
    return answer([]);
  }));
});

const open = (at: string) => render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={[at]}><AppRoutes /></MemoryRouter></QueryClientProvider>);

it("a scene shows what is wrong with it, and keeps working without 3-D", async () => {
  open("/scenes/yard");
  await screen.findByText(/cannot draw in 3-D/);
  const wrong = await screen.findByTestId("scene-check");
  expect(wrong).toHaveTextContent("Something is wrong");
  expect(wrong).toHaveTextContent("turn the axes");
  fireEvent.click(within(screen.getByRole("list", { name: "Photos" })).getByRole("button", { name: /b\.jpg/ }));
  bad = "one photo must stay for the training";
  fireEvent.change(screen.getByLabelText("Used for"), { target: { value: "test" } });
  await screen.findByText(/must stay for the training/);
  expect(calls.find((c) => c.method === "PUT")?.body).toEqual({ test: ["a.jpg", "b.jpg"], unused: [] });
  fireEvent.change(screen.getByLabelText("Version"), { target: { value: "v1" } });
  await waitFor(() => expect(screen.getByLabelText("Used for")).toBeDisabled());
});

it("without COLMAP the dialog says how to get it", async () => {
  open("/data");
  fireEvent.click(await screen.findByRole("button", { name: "Add a scene" }));
  fireEvent.click(await screen.findByRole("radio", { name: "Find them with COLMAP" }));
  await screen.findByText(/apt install colmap/);
  fireEvent.change(screen.getByLabelText("Photos or video"), { target: { value: "/p" } });
  expect(screen.getByRole("button", { name: "Queue" })).toBeDisabled();
  fireEvent.click(screen.getByRole("radio", { name: "Cameras are known" }));
  fireEvent.click(screen.getByRole("button", { name: "Import" }));
  await waitFor(() => expect(calls.find((c) => c.url === "/api/scenes" && c.method === "POST")?.body).toMatchObject({ source: "/p" }));
});
