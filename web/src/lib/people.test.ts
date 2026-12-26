import { beforeEach, expect, it } from "vitest";

import { annotator, annotatorHeader, cleanName, nameList, setAnnotator } from "./people";

beforeEach(() => localStorage.clear());

it("keeps a name and sends it as ASCII", () => {
  expect(annotatorHeader()).toEqual({});
  expect(setAnnotator("  小  明 ")).toBe("小 明");
  expect(annotator()).toBe("小 明");
  expect(annotatorHeader()).toEqual({ "x-annotator": "%E5%B0%8F%20%E6%98%8E" });
  setAnnotator(" ");
  expect(annotatorHeader()).toEqual({});
});

it("cleans names like the server", () => {
  expect(cleanName("-")).toBe("");
  expect(cleanName("x".repeat(80))).toHaveLength(60);
  expect(nameList("Ann, 小明，Bo、Ann\n\n Cy ")).toEqual(["Ann", "小明", "Bo", "Cy"]);
});
