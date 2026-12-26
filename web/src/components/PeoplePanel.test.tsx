import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { expect, it } from "vitest";

import "../i18n";
import type { Agreement } from "../lib/annotate";
import { AgreementReport } from "./PeoplePanel";

const rep: Agreement = {
  task: "detect", first: { id: 1, name: "default" }, second: { id: 2, name: "default (Bo)" }, items: 2, waiting: 3, unshared: 0,
  classes: null, pixels: null, shapes: { first: 3, second: 4, paired: 3, f1: 0.571, iou: 0.5, overlap: 0.93, texts: null, points: null },
  pairs: [{ first: "dog", second: "cat", count: 1 }, { first: "-", second: "dog", count: 1 }],
  files: [{ first: 10, second: 20, name: "a.png", score: 0.4, by: ["Ann", ""], settled: false, differs: true }, { first: 11, second: 21, name: "b.png", score: 1, by: ["", ""], settled: false, differs: false }],
};
const show = (r: Agreement) => render(<MemoryRouter><AgreementReport rep={r} /></MemoryRouter>);

it("lists the numbers and links both versions of a file that differs", () => {
  show(rep);
  expect(screen.getByText("57.1%")).toBeTruthy();
  expect(screen.getByText("3 / 4")).toBeTruthy();
  expect(screen.getByRole("link", { name: "Ann" }).getAttribute("href")).toBe("/annotate/10");
  expect(screen.getByRole("link", { name: "default (Bo)" }).getAttribute("href")).toBe("/annotate/20");
  expect(screen.queryByText("b.png")).toBeNull();
});

it("says so when nothing was compared or everything is the same", () => {
  show({ ...rep, items: 0, shapes: null, pairs: [], files: [] });
  expect(screen.getByTestId("agreement").textContent).toContain("0");
  expect(screen.queryByText(/everywhere|完全一致/)).toBeNull();
});
