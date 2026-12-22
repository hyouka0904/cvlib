import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { MemoryRouter } from "react-router-dom";
import { expect, it, vi } from "vitest";

import "../i18n";
import { CommandPalette, usePageCommands, usePalette } from "./CommandPalette";

it("runs a page command with the page's current state, not the one it was offered with", () => {
  Element.prototype.scrollIntoView ??= () => {};
  globalThis.fetch = vi.fn(() => new Promise<Response>(() => {}));
  const ran = vi.fn();
  function Page() {
    const [n, setN] = useState(0);
    usePageCommands("page", [{ id: "x", group: "Page", label: "Save the page", run: () => ran(n) }]);
    return <button type="button" onClick={() => setN(n + 1)}>edit</button>;
  }
  render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><Page /><CommandPalette /></MemoryRouter></QueryClientProvider>);
  fireEvent.click(screen.getByText("edit"));
  fireEvent.click(screen.getByText("edit"));
  act(() => usePalette.getState().setOpen(true));
  fireEvent.click(screen.getByText("Save the page"));
  expect(ran).toHaveBeenCalledExactlyOnceWith(2);
});
