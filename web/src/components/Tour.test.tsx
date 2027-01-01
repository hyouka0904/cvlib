import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { AppRoutes } from "../App";
import { TOUR_KEY, TOUR_STEPS, useTour } from "./Tour";

beforeEach(() => {
  setLang("en");
  act(() => useTour.setState({ step: null }));
  const system = { version: "0.1", python: "3.12", torch: "2", platform: "linux", cpu_count: 4, cvlib_home: "/h", cuda: null, gpus: [], disk: { total: 100, free: 50 }, scheduler: { running: true, gpus: [], reserved: [], max_cpu_jobs: 1 } };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const body = url.startsWith("/api/system") ? system : [];
    return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
  }));
  vi.stubGlobal("WebSocket", class { close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}><AppRoutes /></MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("guided tour", () => {
  it("starts on the first visit and walks forward and back", async () => {
    localStorage.removeItem(TOUR_KEY);
    renderAt("/");
    expect(await screen.findByRole("dialog", { name: "Welcome to cvlib" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Show me around" }));
    expect(screen.getByRole("dialog", { name: "Try a model" })).toBeInTheDocument();
    expect(screen.getByText(`1 / ${TOUR_STEPS.length - 2}`)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByRole("dialog", { name: "Paper vs cvlib" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(screen.getByRole("dialog", { name: "Try a model" })).toBeInTheDocument();
    // Ctrl K does not open the palette underneath
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    expect(screen.queryByPlaceholderText("Search or type a command…")).not.toBeInTheDocument();
  });

  it("leaves a direct link alone on the first visit", async () => {
    localStorage.removeItem(TOUR_KEY);
    renderAt("/pipelines");
    expect(await screen.findByRole("heading", { name: "Pipelines" })).toBeInTheDocument();
    expect(screen.queryByTestId("tour")).not.toBeInTheDocument();
  });

  it("can be skipped and then stays away", async () => {
    localStorage.removeItem(TOUR_KEY);
    const { unmount } = renderAt("/");
    fireEvent.click(await screen.findByRole("button", { name: "Skip tour" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(localStorage.getItem(TOUR_KEY)).toBe("1");
    unmount();
    renderAt("/");
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeInTheDocument();
    expect(screen.queryByTestId("tour")).not.toBeInTheDocument();
  });

  it("closes with Escape and is marked done after the last step", async () => {
    localStorage.removeItem(TOUR_KEY);
    renderAt("/");
    await screen.findByRole("dialog", { name: "Welcome to cvlib" });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("tour")).not.toBeInTheDocument();
    expect(localStorage.getItem(TOUR_KEY)).toBe("1");

    localStorage.removeItem(TOUR_KEY);
    act(() => useTour.getState().go(TOUR_STEPS.length - 1));
    expect(screen.queryByRole("button", { name: "Skip tour" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(screen.queryByTestId("tour")).not.toBeInTheDocument();
    expect(localStorage.getItem(TOUR_KEY)).toBe("1");
  });

  it("ends at the first steps, which it talks about", async () => {
    const scrolled = vi.fn(function (this: HTMLElement) { return this.dataset.tour; });
    HTMLElement.prototype.scrollIntoView = scrolled;
    const state = { data: false, dataset: null, trained: null, finished: null, compared: false };
    const other = fetch;
    vi.stubGlobal("fetch", vi.fn(async (url: string) => (url.startsWith("/api/first-steps") ? new Response(JSON.stringify(state), { headers: { "content-type": "application/json" } }) : other(url))));
    renderAt("/");
    await screen.findByRole("heading", { name: "First steps" });
    act(() => useTour.getState().go(TOUR_STEPS.length - 1));
    expect(scrolled).toHaveLastReturnedWith("steps");
    act(() => useTour.getState().end());
  });

  it("restarts from Settings and opens on the overview", async () => {
    renderAt("/settings");
    expect(screen.queryByTestId("tour")).not.toBeInTheDocument();
    fireEvent.click(await screen.findByRole("button", { name: "Start the tour" }));
    expect(await screen.findByRole("dialog", { name: "Welcome to cvlib" })).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeInTheDocument();
  });

  it("keeps focus where the user put it while the page scrolls", async () => {
    localStorage.removeItem(TOUR_KEY);
    let n = 0; // a target that moves on every measurement, as during a scroll
    const rect = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(() => {
      n += 1;
      return { top: 100 + n, left: 100, width: 300, height: 200, right: 400, bottom: 300 + n, x: 100, y: 100 + n, toJSON: () => ({}) } as DOMRect;
    });
    renderAt("/");
    fireEvent.click(await screen.findByRole("button", { name: "Show me around" }));
    const next = screen.getByRole("button", { name: "Next" });
    next.focus();
    act(() => { window.dispatchEvent(new Event("scroll")); });
    act(() => { window.dispatchEvent(new Event("resize")); });
    expect(document.activeElement).toBe(next);
    rect.mockRestore();
  });

  it("speaks Traditional Chinese", async () => {
    setLang("zh-TW");
    localStorage.removeItem(TOUR_KEY);
    renderAt("/");
    expect(await screen.findByRole("dialog", { name: "歡迎使用 cvlib" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "跳過引導" })).toBeInTheDocument();
    setLang("en");
  });
});
