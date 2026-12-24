import { mkdirSync, copyFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, type Locator, type Page } from "@playwright/test";

import { jobDone, json, test } from "./base";

test.describe.configure({ mode: "serial" });

const home = resolve(process.env.E2E_HOME ?? "e2e-home");
const ready = (l: Locator) => expect(l).toHaveAttribute("data-state", "ready", { timeout: 60_000 });

/** How much of a 3-D picture is drawn on, and its mean colour there. */
const drawn = (page: Page, n = 0) => page.getByTestId("shape3d").nth(n).locator("canvas").evaluate((c: HTMLCanvasElement) => {
  const two = document.createElement("canvas");
  two.width = 200; two.height = 150;
  const g = two.getContext("2d")!;
  g.drawImage(c, 0, 0, 200, 150);
  const d = g.getImageData(0, 0, 200, 150).data;
  let n = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 100) n++;
  return n / (200 * 150);
});

test("a scene: cameras, check, split and snapshot", async ({ page }) => {
  for (const s of await json(page, "/api/scenes")) await page.request.delete(`/api/scenes/${s.name}`); // of an earlier run
  await page.goto("/data");
  await page.getByRole("button", { name: "Make a practice scene" }).click();
  await page.waitForURL(/\/scenes\/practice/);
  const box = page.getByTestId("shape3d");
  await ready(box);
  await expect.poll(() => drawn(page)).toBeGreaterThan(0.005);
  await expect(page.getByTestId("scene-check")).toContainText("They fit", { timeout: 60_000 });
  await page.getByLabel("Show the real surface").check();
  await ready(box);
  await expect(page.getByTestId("shape-facts").nth(1)).toContainText("triangles");
  await page.getByRole("list", { name: "Photos" }).getByRole("button", { name: /view_003/ }).click();
  await page.getByLabel("Used for").selectOption("unused");
  await expect(page.getByText("24 photos: 20 training, 3 test")).toBeVisible();
  await page.getByLabel("Test: every N-th").fill("4");
  await page.getByRole("button", { name: "Apply" }).click();
  await expect(page.getByText("24 photos: 17 training, 6 test")).toBeVisible();
  const before = await drawn(page);
  await page.getByRole("button", { name: "Look from here" }).click();
  await expect.poll(async () => Math.abs((await drawn(page)) - before)).toBeGreaterThan(0.05);
  await page.getByRole("button", { name: "Make a snapshot" }).click();
  await expect(page.getByLabel("Version")).toHaveValue("v1");
  await expect(page.getByLabel("Used for")).toBeDisabled();
});

test("pictures from outside are scored on the test photos", async ({ page }) => {
  const scene = await json(page, "/api/scenes/practice?snapshot=v1");
  const out = `${home}/e2e-renders`;
  mkdirSync(out, { recursive: true });
  for (const v of scene.views.filter((x: { split: string }) => x.split === "test")) copyFileSync(`${home}/scenes/practice/images/${v.name}`, `${out}/${v.name}`);
  await page.goto("/compare");
  await page.getByRole("button", { name: "Evaluate an external model" }).click();
  await page.locator("#ex-task").selectOption("novel_view");
  await page.locator("#ex-file").fill(out);
  await page.locator("#ex-lpips").selectOption("none");
  await expect(page.locator("#ex-data")).toContainText("practice / v1");
  await page.getByRole("button", { name: "Check the files" }).click();
  await expect(page.getByRole("status").filter({ hasText: "6 to score" })).toBeVisible();
  await page.getByRole("button", { name: "Evaluate", exact: true }).click();
  await page.waitForURL(/\/experiments\/\d+/);
  await jobDone(page, Number(page.url().match(/experiments\/(\d+)/)![1]));
  await expect(page.getByTestId("report-PSNR")).toHaveText("100");
  await expect(page.getByTestId("report-SSIM")).toHaveText("1");
});

test("two 3-D files move together", async ({ page }) => {
  const mesh = `${home}/scenes/practice/mesh.ply`;
  await page.goto(`/3d?${new URLSearchParams([["path", mesh], ["path", mesh]])}`);
  const [a, b] = [page.getByTestId("shape3d").nth(0), page.getByTestId("shape3d").nth(1)];
  await ready(a); await ready(b);
  await expect.poll(() => drawn(page, 1)).toBeGreaterThan(0.1);
  const first = await drawn(page, 1);
  const at = (await a.boundingBox())!;
  await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2);
  for (let i = 0; i < 4; i++) await page.mouse.wheel(0, 400);
  await expect.poll(() => drawn(page, 1)).toBeLessThan(0.75 * first);
  expect(Math.abs((await drawn(page, 0)) - (await drawn(page, 1)))).toBeLessThan(0.01);
});
