import { describe, expect, it } from "vitest";

import {
  acceptPending, changedPart, deflate, fillChanges, fillRegion, histogram, inflate, maskRgba, palette, polygonPixels, proposeRegion, strokePixels, rejectPending,
  unknownValues, visiblePending,
} from "./semseg";

const W = 6, H = 4;
const grid = (rows: string[]) => Uint8Array.from(rows.join("").split("").map(Number));

describe("polygonPixels", () => {
  it("fills pixels whose centre is inside", () => {
    // rectangle x 1..4, y 1..3: centres 1.5..3.5 in x and 1.5..2.5 in y
    const m = polygonPixels([1, 1, 4, 1, 4, 3, 1, 3], W, H);
    expect(Array.from(m)).toEqual(Array.from(grid(["000000", "011100", "011100", "000000"])));
  });
  it("clips to the image and needs three points", () => {
    const m = polygonPixels([-5, -5, 50, -5, 50, 50, -5, 50], W, H);
    expect(histogram(m)[1]).toBe(W * H);
    expect(histogram(polygonPixels([0, 0, 3, 3], W, H))[1]).toBe(0);
  });
  it("covers a triangle's inside only", () => {
    const m = polygonPixels([0, 0, 4, 0, 0, 4], 4, 4);
    expect(Array.from(m)).toEqual(Array.from(grid(["1110", "1100", "1000", "0000"])));
  });
});

describe("overlap rule", () => {
  const label = grid(["220000", "220000", "000000", "000000"]);
  const region = grid(["111000", "111000", "000000", "000000"]);
  it("overwrite replaces other classes, keep fills only unlabelled pixels", () => {
    expect(Array.from(fillRegion(label, region, 3, "overwrite"))).toEqual(Array.from(grid(["333000", "333000", "000000", "000000"])));
    expect(Array.from(fillRegion(label, region, 3, "keep"))).toEqual(Array.from(grid(["223000", "223000", "000000", "000000"])));
  });
  it("the preview counts exactly the pixels the fill changes", () => {
    for (const rule of ["overwrite", "keep"] as const) {
      const after = fillRegion(label, region, 3, rule);
      const changed = fillChanges(label, region, 3, rule);
      const diff = Array.from(after).map((v, i) => Number(v !== label[i]));
      expect(Array.from(changed)).toEqual(diff);
    }
    expect(histogram(fillChanges(label, region, 2, "overwrite"))[1]).toBe(2); // same class: no change
  });
  it("erasing clears to unlabelled whatever the rule", () => {
    expect(histogram(fillRegion(label, region, 0, "keep"))[2]).toBe(0);
  });
});

describe("pending", () => {
  const label = grid(["100000", "000000", "000000", "000000"]);
  const pending = grid(["220000", "220000", "000022", "000000"]);
  it("accept keeps labels, takes pending where unlabelled and clears what it accepted", () => {
    const r = acceptPending(label, pending);
    expect(Array.from(r.label)).toEqual(Array.from(grid(["120000", "220000", "000022", "000000"])));
    expect(histogram(r.pending)[0]).toBe(W * H);
  });
  it("accept and reject inside a region leave the rest pending", () => {
    const region = grid(["111111", "000000", "000000", "000000"]);
    const r = acceptPending(label, pending, region);
    expect(Array.from(r.label.slice(0, 6))).toEqual([1, 2, 0, 0, 0, 0]);
    expect(histogram(r.pending)[2]).toBe(4);
    expect(histogram(rejectPending(pending, region))[2]).toBe(4);
    expect(histogram(rejectPending(pending))[2]).toBe(0);
  });
  it("accept drops pending pixels of classes the project no longer has", () => {
    const p = grid(["230000", "000000", "000000", "000000"]);
    const r = acceptPending(grid(["000000", "000000", "000000", "000000"]), p, null, [1, 2]);
    expect(Array.from(r.label.slice(0, 3))).toEqual([2, 0, 0]);
    expect(histogram(r.pending)[0]).toBe(W * H);
  });
  it("labels hide pending pixels", () => {
    expect(visiblePending(label, pending)[0]).toBe(0);
  });
});

describe("colours and values", () => {
  it("maps classes to colours, unlabelled transparent, in a part of the image", () => {
    const m = Uint8Array.from([0, 1, 2, 2, 1, 0]), colors = palette(new Map([[1, "#ff0000"], [2, "#00ff00"]]));
    expect(Array.from(maskRgba(m, colors, 3, [0, 0, 3, 1]))).toEqual([0, 0, 0, 0, 255, 0, 0, 255, 0, 255, 0, 255]);
    expect(Array.from(maskRgba(m, colors, 3, [1, 0, 1, 2]))).toEqual([255, 0, 0, 255, 255, 0, 0, 255]);
  });
  it("finds the part that an edit changed", () => {
    let seed = 1;
    const rnd = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
    for (let k = 0; k < 400; k++) {
      const w = 1 + rnd(9), h = 1 + rnd(7), a = Uint8Array.from({ length: w * h }, () => rnd(3)), b = a.slice();
      const at = Array.from({ length: rnd(4) }, () => rnd(w * h));
      for (const i of at) b[i] = a[i] + 1;
      const xs = at.map((i) => i % w), ys = at.map((i) => Math.floor(i / w)), x = Math.min(...xs), y = Math.min(...ys);
      expect(changedPart(a, b, w, h)).toEqual(at.length ? [x, y, Math.max(...xs) - x + 1, Math.max(...ys) - y + 1] : null);
      expect(changedPart(new Uint8Array([9, ...a]).subarray(1), b, w, h)).toEqual(changedPart(a, b, w, h)); // not at a multiple of 4 bytes
    }
  });
  it("finds values that are not project classes", () => {
    expect(unknownValues(Uint8Array.from([0, 1, 7, 7, 255]), [1, 2])).toEqual([7, 255]);
  });
});

describe("zlib round trip", () => {
  it("inflate(deflate(x)) == x and the stream has a zlib header", async () => {
    const data = Uint8Array.from({ length: 5000 }, (_, i) => (i * 7) % 5);
    const z = await deflate(data);
    expect(z[0]).toBe(0x78); // zlib header, as Python's zlib.compress writes
    expect(Array.from(await inflate(z))).toEqual(Array.from(data));
  });
});

describe("brush strokes and proposals", () => {
  const on = (m: Uint8Array) => Array.from(m).reduce<number[]>((a, v, i) => (v ? [...a, i] : a), []);
  it("covers the pixel centres within the radius along the whole path", () => {
    expect(on(strokePixels([2.5, 2.5], 1, 5, 5))).toEqual([12]);
    expect(on(strokePixels([2.5, 2.5], 2, 5, 5))).toEqual([7, 11, 12, 13, 17]);
    expect(on(strokePixels([0.5, 0.5, 4.5, 0.5], 1, 5, 5))).toEqual([0, 1, 2, 3, 4]); // no gaps between two points
    expect(on(strokePixels([-3, -3, 9, -3], 2, 5, 5))).toEqual([]);
  });
  it("proposes only where nothing is labelled", () => {
    expect(Array.from(proposeRegion(Uint8Array.of(0, 2, 0), Uint8Array.of(3, 0, 3), Uint8Array.of(1, 1, 0), 1))).toEqual([1, 0, 3]);
  });
});
