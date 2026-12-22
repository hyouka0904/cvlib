import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ann, type Project } from "../lib/annotate";
import { ProjectsCard } from "./Overview";

const project = (id: number, over: Partial<Project> = {}): Project => ({
  id, name: `p${id}`, task: "detect", labels: [], tags: [], created_at: id, items: 3,
  datasets: [{ id: id * 10, project_id: id, name: "default", created_at: 0 }], ...over,
});
const open = () => render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><ProjectsCard /></MemoryRouter></QueryClientProvider>);

describe("projects on the overview", () => {
  afterEach(() => vi.restoreAllMocks());
  it("links the newest projects to their first dataset", async () => {
    setLang("en");
    vi.spyOn(ann, "projects").mockResolvedValue([project(1), project(2, { task: "keypoint", datasets: [] }), ...[3, 4, 5, 6, 7].map((i) => project(i))]);
    open();
    const newest = await screen.findByRole("link", { name: /p7/ });
    expect(newest.getAttribute("href")).toBe("/data/70");
    expect(newest.textContent).toContain("1 datasets · 3 items");
    expect(screen.getByRole("link", { name: /p2/ }).getAttribute("href")).toBe("/data"); // it has no dataset
    expect(screen.queryByText("p1")).toBeNull(); // six at most
  });
  it("offers to create one when there is none", async () => {
    setLang("en");
    vi.spyOn(ann, "projects").mockResolvedValue([]);
    open();
    expect((await screen.findByRole("link", { name: "Create one" })).getAttribute("href")).toBe("/data");
  });
});
