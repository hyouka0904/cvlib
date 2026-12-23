import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { expect, it, vi } from "vitest";

import { setLang } from "../i18n";
import { Live } from "./Live";

it("starts a stream, shows its picture and numbers, and stops it", async () => {
  setLang("en");
  let state = "";
  const posted: unknown[] = [];
  const stream = () => ({ id: "a1", source: "0", kind: "camera", state, error: null, created: 1, frames: 10, skipped: 5, source_fps: 30, width: 64, height: 48, recipe: "builtin/recipes/x.yaml", weights: null, conf: 0.3, fps: 12.34, latency_ms: { mean: 80, p95: 95 }, model_ms: 70 });
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    let body: unknown = [];
    if (url === "/api/streams" && init?.method === "POST") { posted.push(JSON.parse(String(init.body))); state = "running"; body = stream(); }
    else if (url === "/api/streams") body = state ? [stream()] : [];
    else if (url === "/api/streams/a1/stop") { state = "stopped"; body = stream(); }
    else if (url === "/api/streams/a1") body = { ...stream(), result: { detections: [] } };
    else if (url === "/api/recipes") body = [{ id: "builtin/recipes/dfine_s_coco.yaml", name: "dfine_s_coco", task: "detect" }, { id: "builtin/recipes/vid.yaml", name: "vid", task: "video" }];
    else if (url === "/api/tasks") body = [{ name: "video", inputs: "video" }, { name: "detect", inputs: "image" }];
    return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
  }));
  render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><Live /></MemoryRouter></QueryClientProvider>);
  expect(await screen.findByText(/No streams yet/)).toBeInTheDocument();
  await waitFor(() => expect(screen.queryByRole("option", { name: /dfine_s_coco/ })).toBeInTheDocument());
  await waitFor(() => expect(screen.queryByRole("option", { name: /vid/ })).toBeNull());
  fireEvent.click(screen.getByRole("button", { name: "Start" }));
  expect(await screen.findByTestId("live-picture")).toHaveAttribute("src", "/api/streams/a1/video");
  expect(posted[0]).toMatchObject({ source: "0", loop: false, recipe: "builtin/recipes/dfine_s_coco.yaml" });
  expect(screen.getByText("12.3")).toBeInTheDocument();
  expect(screen.getByText("5 / 15")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  await waitFor(() => expect(screen.getByTestId("live-picture")).toHaveAttribute("src", "/api/streams/a1/picture"));
});
