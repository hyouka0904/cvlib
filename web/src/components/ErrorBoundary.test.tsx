import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import "../i18n";
import { setLang } from "../i18n";
import { ErrorBoundary } from "./ErrorBoundary";

const Broken = () => { throw new Error("no such pixel"); };

describe("ErrorBoundary", () => {
  afterEach(() => vi.restoreAllMocks());
  it("shows the error in place of the page and starts fresh on another address", () => {
    setLang("en");
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const { rerender } = render(<><nav>menu</nav><ErrorBoundary at="/a"><Broken /></ErrorBoundary></>);
    expect(screen.getByText("menu")).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("no such pixel");
    rerender(<><nav>menu</nav><ErrorBoundary at="/b"><p>fine</p></ErrorBoundary></>);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("fine")).toBeTruthy();
  });
});
