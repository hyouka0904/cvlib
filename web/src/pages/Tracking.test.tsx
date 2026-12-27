import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import "../i18n";
import type { MetricRow, TrackingInfo } from "../lib/api";
import { Metrics } from "./Tracking";

const row = (hota: number): MetricRow => ({ HOTA: hota, HOTA_alpha: [hota, hota] });
const info = (sequences: string[]) => ({ evaluation: { node: "e", tracks_node: "t", all: row(0.5), per_class: { person: row(0.4) }, per_sequence: sequences.map((_, i) => row((i + 1) / 10)), sequences } }) as unknown as TrackingInfo;
const names = () => [...screen.getByTestId("metrics").querySelectorAll("tbody th")].map((x) => x.textContent);

it("shows the numbers of the chosen sequence next to those of all", () => {
  render(<Metrics info={info(["a", "b"])} seq="b" />);
  expect(names()).toEqual(["All", "b", "person"]);
  expect(screen.getByTestId("metrics").querySelectorAll("tbody tr")[1]).toHaveTextContent("20.0");
});

it("shows a single sequence once", () => {
  render(<Metrics info={info(["a"])} seq="a" />);
  expect(names()).toHaveLength(2);
});
