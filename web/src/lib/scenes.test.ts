import { expect, test } from "vitest";

import { farToNear, frustum, is3d, sourcesOf, unpack, upOf, viewerUrl, type SceneCamera, type SceneView } from "./scenes";

const view = (more: Partial<SceneView> = {}): SceneView => ({ name: "a", split: "train", camera: 0, R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0], center: [0, 0, 0], ...more });
const camera: SceneCamera = { width: 200, height: 100, fx: 100, fy: 100, cx: 100, cy: 50, distorted: false, fisheye: false };

test("the viewer's format is read as it was written", () => {
  let head = JSON.stringify({ kind: "points", name: "x", count: 2, total: 5, shown: "part", note: "", center: [0, 0, 0], radius: 1, arrays: { position: ["f4", 0, 6], color: ["u1", 24, 6] } });
  head += " ".repeat((4 - (head.length % 4)) % 4);
  const data = new Uint8Array(8 + head.length + 24 + 8);
  data.set(new TextEncoder().encode("CVS1"));
  new DataView(data.buffer).setUint32(4, head.length, true);
  data.set(new TextEncoder().encode(head), 8);
  data.set(new Uint8Array(new Float32Array([1, 2, 3, 4, 5, 6]).buffer), 8 + head.length);
  data.set([9, 8, 7, 6, 5, 4], 8 + head.length + 24);
  const p = unpack(data.buffer);
  expect([...p.position]).toEqual([1, 2, 3, 4, 5, 6]);
  expect([...p.color!]).toEqual([9, 8, 7, 6, 5, 4]);
  expect(p.index).toBeUndefined();
  expect(p.total).toBe(5);
  expect(() => unpack(new ArrayBuffer(3))).toThrow();
});

test("splats are drawn from far to near", () => {
  const n = 500, position = new Float32Array(3 * n).map(() => Math.random() * 10 - 5);
  const d: [number, number, number] = [0.6, 0, 0.8];
  const order = farToNear(position, d, new Uint32Array(n));
  expect(new Set(order).size).toBe(n);
  const depth = [...order].map((i) => position[3 * i] * d[0] + position[3 * i + 2] * d[2]);
  depth.slice(1).forEach((z, i) => expect(z).toBeLessThanOrEqual(depth[i] + 1e-3));
  expect([...farToNear(new Float32Array(9), d, new Uint32Array(3))].sort()).toEqual([0, 1, 2]); // all at one place
});

test("up is against the cameras' downward axis, and a frustum holds the picture", () => {
  expect(upOf([view()])).toEqual([0, -1, 0]);
  expect(upOf([])).toEqual([0, 1, 0]);
  const p = frustum(view({ center: [1, 1, 1] }), camera, 2);
  expect(p.length % 6).toBe(0);
  expect(p.slice(0, 6)).toEqual([1, 1, 1, -1, 0, 3]); // the upper left corner at a distance of 2
});

test("the address names what is shown", () => {
  const url = viewerUrl({ path: "/a b/x.ply" }, { job: 3, file: "out/m:1.glb" });
  expect(sourcesOf(new URLSearchParams(url.split("?")[1]))).toEqual([{ path: "/a b/x.ply" }, { job: 3, file: "out/m:1.glb" }]);
  expect(sourcesOf(new URLSearchParams("job=x&path="))).toEqual([]);
  expect([is3d("a.PLY"), is3d("a.png")]).toEqual([true, false]);
});
