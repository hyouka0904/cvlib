import { describe, expect, it } from "vitest";
import { typesText } from "./MaskAnnotate";

const input = (type: string) => Object.assign(document.createElement("input"), { type });

describe("typesText", () => {
  it("leaves the editor keys to radios, checkboxes and sliders", () => {
    for (const type of ["radio", "checkbox", "range"]) expect(typesText(input(type))).toBe(false);
    expect(typesText(document.createElement("button"))).toBe(false);
    expect(typesText(null)).toBe(false);
  });
  it("keeps the keys in fields that take text", () => {
    expect(typesText(input("text"))).toBe(true);
    expect(typesText(input("number"))).toBe(true);
    expect(typesText(document.createElement("textarea"))).toBe(true);
    expect(typesText(document.createElement("select"))).toBe(true);
  });
});
