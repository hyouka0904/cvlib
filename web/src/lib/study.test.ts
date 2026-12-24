import { describe, expect, it } from "vitest";

import { parseVariants, removable, StudyTextError, withoutVariants } from "./study";

describe("the text of variants", () => {
  it("reads settings, recipes and nodes", () => {
    expect(parseVariants("lr 0.02: optim.lr=0.02 train.batch=8\n\nother: recipe=rtmdet_s\nReLU: node:act.type=my.py:ReLU node:act.args.slope=0.1 node:act.args.sizes=[1, 2]\nrange: augment.scale=[0.5, 2.0]")).toEqual({
      "lr 0.02": { set: ["optim.lr=0.02", "train.batch=8"] },
      other: { recipe: "rtmdet_s" },
      ReLU: { nodes: { act: { type: "my.py:ReLU", args: { slope: 0.1, sizes: [1, 2] } } } },
      range: { set: ["augment.scale=[0.5, 2.0]"] },
    });
  });
  it.each(["lr 0.02", "a: b", "a: =1", "a: node:x.size=1", "a: k=1\na: k=2", ": k=1"])("refuses %s", (text) => expect(() => parseVariants(text)).toThrow(StudyTextError));
});

it("names two parts of the same name apart", () => {
  expect(withoutVariants(["node:iou", "loss:iou", "aug:hsv"], (p) => `no ${p}`)).toEqual({
    "no iou": { without: ["node:iou"] }, "no loss:iou": { without: ["loss:iou"] }, "no hsv": { without: ["aug:hsv"] } });
});

it("lists what can go", () => {
  const groups = removable({ nodes: [{ id: "a", type: "Conv", group: null, out: ["8x2x2"], without: "node:a", problem: "why" }], losses: [], augment: [{ name: "scale", value: [0.5, 2], without: "aug:scale" }],
    settings: [{ key: "lr", value: 1, without: null }, { key: "ema", value: 0.9, without: "ema" }] });
  expect(groups.map((g) => [g.group, g.items.map((i) => `${i.label} ${i.detail} ${i.problem}`.trim())])).toEqual([["nodes", ["a Conv · 8x2x2 why"]], ["augment", ["scale [0.5,2]"]], ["settings", ["ema 0.9"]]]);
});
