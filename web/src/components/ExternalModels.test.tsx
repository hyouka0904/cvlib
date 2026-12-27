import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { AppRoutes } from "../App";
import contract from "../contract.json";
import { setLang } from "../i18n";
import { externalBody, type ExternalForm } from "./ExternalModels";

const options = contract.external_options;
const form: ExternalForm = {
  source: "onnx", task: "detect", name: "", file: "C:\\models\\their.v2.onnx", data: "", ann: "/d/val.json", images: "/d/val", classes: "cat\n-\ndog\n\n", labels: "", empty: true, own: false,
  size: "480x640", resize: "letterbox", color: "bgr", pixels: "raw", format: "yolo", activation: "", nms: "0.6", limit: "20",
  order: true, ssim: "valid", lpips: "none", points: "5000", threshold: "0.05", unit: "m", align: "none",
};

describe("the description of a form", () => {
  it("holds what belongs to the source and the task", () => {
    expect(externalBody(form, undefined, options.detect)).toEqual({ limit: 20, spec: {
      task: "detect", name: "their.v2", data: { ann_file: "/d/val.json", img_dir: "/d/val" }, onnx: "C:\\models\\their.v2.onnx", classes: ["cat", null, "dog"],
      input: { size: [480, 640], resize: "letterbox", color: "bgr", divide: 1 }, output: { format: "yolo", nms: 0.6 } } });
    expect(externalBody({ ...form, own: true, classes: "" }, undefined, options.detect).spec).not.toHaveProperty("input");
    const masks = externalBody({ ...form, source: "predictions", task: "semantic_seg", file: "/out/masks/", ann: "/d/set", classes: "", name: "m" }, undefined, options.semantic_seg);
    expect(masks).toEqual({ limit: null, spec: { task: "semantic_seg", name: "m", data: { root: "/d/set" }, predictions: "/out/masks/", allow_empty: true } });
    const views = externalBody({ ...form, source: "predictions", task: "novel_view", file: "/out", ann: "/s/scene.json", name: "m" }, undefined, options.novel_view);
    expect(views.spec).toEqual({ task: "novel_view", name: "m", data: { scene: "/s/scene.json" }, predictions: "/out", views: { order: true, ssim: "valid", lpips: "none" } });
    const shape = externalBody({ ...form, source: "predictions", task: "shape", file: "/a.ply", ann: "/b.ply", name: "m" }, undefined, options.shape);
    expect(shape.spec).toEqual({ task: "shape", name: "m", data: { shape: "/b.ply" }, predictions: "/a.ply", shape: { points: 5000, threshold: 0.05, align: "none", unit: "m" } });
  });
});

describe("the external models of the compare page", () => {
  const posts: { url: string; body: { spec: Record<string, unknown> } }[] = [];
  const answers: Record<string, unknown> = {
    "/api/external/options": options,
    "/api/external": [{ name: "their net", task: "detect", metric: "AP", metrics: { AP: 0.412 }, dataset: "val", images: 50, trial: true, _job: 7, external: { from: "predictions", info: { source: "a paper", params: 7e6 } } }],
    "/api/external/data": [{ label: "cars / v1", task: "detect", source: "snapshot", data: { ann_file: "/s/val.json", img_dir: "/" } }, { label: "faces", task: "classify", source: "recipe", data: { root: "/f" } }],
  };
  beforeEach(() => {
    setLang("en");
    posts.length = 0;
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      const path = url.split("?")[0];
      if (init?.method === "POST") {
        posts.push({ url: path, body: JSON.parse(init.body as string) });
        const refused = path.endsWith("/check") && posts.length === 1;
        const body = refused ? { detail: "3 of 50 images have no prediction" } : path.endsWith("/check") ? { task: "detect", images: 50, classes: ["car"], dataset: "val", metric: "AP", empty: 3 } : { id: 9 };
        return new Response(JSON.stringify(body), { status: refused ? 422 : 200, headers: { "content-type": "application/json" } });
      }
      return new Response(JSON.stringify(answers[path] ?? []), { headers: { "content-type": "application/json" } });
    }));
    vi.stubGlobal("WebSocket", class { close() {} });
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  });

  it("lists them apart, checks the files, and queues an evaluation", async () => {
    render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={["/compare"]}><AppRoutes /></MemoryRouter></QueryClientProvider>);
    const row = within((await screen.findByRole("link", { name: "their net" })).closest("tr")!);
    ["External", "AP 41.2", "Trial", "a paper"].forEach((x) => expect(row.getByText(x)).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Evaluate an external model" }));
    const d = within(await screen.findByRole("dialog"));
    const go = d.getByRole("button", { name: "Evaluate" }) as HTMLButtonElement;
    expect(go.disabled).toBe(true);
    await d.findByRole("option", { name: "cars / v1 (own data set)" });
    expect(d.queryByRole("option", { name: "faces" })).toBeNull(); // another task
    fireEvent.change(d.getByLabelText("Predictions"), { target: { value: "/out/r.json" } });
    fireEvent.click(d.getByRole("button", { name: "Check the files" }));
    await d.findByText(/3 of 50 images have no prediction/);
    fireEvent.click(d.getByLabelText(/nothing was found/));
    expect(d.queryByText(/3 of 50/)).toBeNull();
    fireEvent.click(d.getByRole("button", { name: "Check the files" }));
    await d.findByText(/The files fit: 50 images, 1 classes, scored by AP\. 3 images have no prediction/);
    fireEvent.click(go);
    await waitFor(() => expect(posts).toHaveLength(3));
    expect(posts[2]).toEqual({ url: "/api/external", body: { limit: null, spec: { task: "detect", name: "r", data: { ann_file: "/s/val.json", img_dir: "/" }, predictions: "/out/r.json", allow_empty: true } } });
  });
});
