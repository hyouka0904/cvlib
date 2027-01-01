import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { setLang } from "../i18n";
import { ann } from "../lib/annotate";
import { api } from "../lib/api";
import { FirstSteps, useSteps } from "./FirstSteps";
import { InstallCard } from "./InstallCard";

const Where = () => <output>{useLocation().pathname}</output>;
const show = (node: React.ReactNode) => render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter>{node}<Where /></MemoryRouter></QueryClientProvider>);
const nothing = { data: false, dataset: null, trained: null, finished: null, compared: false };

describe("the first steps", () => {
  beforeEach(() => {
    setLang("en");
    localStorage.clear();
    useSteps.getState().show();
    vi.restoreAllMocks();
  });

  it("makes the practice data and opens it", async () => {
    vi.spyOn(api, "firstSteps").mockResolvedValue(nothing);
    vi.spyOn(ann, "practice").mockResolvedValue({ id: 5 } as never);
    show(<FirstSteps />);
    expect((await screen.findByText("Make a dataset")).closest("li")!.getAttribute("aria-current")).toBe("step");
    expect(screen.queryByRole("link", { name: "Compare the result" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Use practice data" }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toBe("/data/5"));
  });

  it("ticks what is done, and can be hidden", async () => {
    const state = vi.spyOn(api, "firstSteps").mockResolvedValue({ data: true, dataset: 8, trained: 4, finished: 3, compared: false });
    const first = show(<FirstSteps />);
    expect((await screen.findByRole("link", { name: "Compare the result" })).getAttribute("href")).toBe("/compare?jobs=3");
    expect(screen.getAllByRole("img", { name: "Done" })).toHaveLength(3);
    expect(screen.getByRole("link", { name: "Open the dataset" }).getAttribute("href")).toBe("/data/8");
    expect(screen.getByRole("link", { name: "Open the experiment" }).getAttribute("href")).toBe("/experiments/4");
    state.mockResolvedValue({ data: true, dataset: 8, trained: 4, finished: 3, compared: true });
    first.unmount();
    show(<FirstSteps />);
    expect(await screen.findByText(/That is the whole way/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Hide" }));
    expect(screen.queryByText("First steps")).toBeNull();
    expect(localStorage.getItem("cvlib.steps.hidden")).toBe("1");
  });
});

describe("the installation", () => {
  const info = { managed: true, version: "1.0", installed: "1.0", packages: ["timm>=1"], busy: null, result: null };
  beforeEach(() => { setLang("en"); vi.restoreAllMocks(); });

  it("finds an update, and adds and removes packages", async () => {
    vi.spyOn(api, "install").mockResolvedValue(info);
    vi.spyOn(api, "latestVersion").mockResolvedValue({ version: "1.1" });
    const change = vi.spyOn(api, "changeInstall").mockResolvedValue(info);
    show(<InstallCard />);
    fireEvent.click(await screen.findByRole("button", { name: "Check for updates" }));
    fireEvent.click(await screen.findByRole("button", { name: "Update now" }));
    await waitFor(() => expect(change).toHaveBeenLastCalledWith("update", undefined));
    await waitFor(() => expect((screen.getByRole("button", { name: "Remove timm>=1" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "Remove timm>=1" }));
    await waitFor(() => expect(change).toHaveBeenLastCalledWith("remove", "timm>=1"));
    fireEvent.change(screen.getByLabelText(/Added packages/), { target: { value: "einops" } });
    await waitFor(() => expect((screen.getByRole("button", { name: "Add" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(change).toHaveBeenLastCalledWith("add", "einops"));
  });

  it("asks to start again after an update, shows a failure, and leaves other installations alone", async () => {
    const spy = vi.spyOn(api, "install").mockResolvedValue({ ...info, installed: "1.1", result: { action: "add", ok: false, text: "no such package" } });
    const first = show(<InstallCard />);
    expect(await screen.findByText(/Version 1.1 is installed/)).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("no such package");
    first.unmount();
    spy.mockResolvedValue({ ...info, managed: false });
    show(<InstallCard />);
    expect(await screen.findByText(/not set up by the installer/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Check for updates" })).toBeNull();
  });
});
