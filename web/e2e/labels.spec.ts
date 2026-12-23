// The editors of the project types whose labels are not plain boxes, on real images and with a real server. Segment Anything's
// answers are given here: its weights are too large to fetch for a test.
import { readFileSync } from "node:fs";
import { expect, type Locator, type Page } from "@playwright/test";

import { json, test } from "./base";

const home = process.env.E2E_HOME ?? "e2e-home";
const set = JSON.parse(readFileSync(`${home}/datasets/synthetic_action/pose/train.json`, "utf8"));
const images: string[] = set.images.slice(0, 2).map((x: { file_name: string }) => `${home}/datasets/synthetic_action/pose/${x.file_name}`);
const [W, H]: number[] = [set.images[0].width, set.images[0].height];
const video = `${home}/datasets/synthetic_action/videos/action-000.mp4`;

async function open(page: Page, task: string, name: string, fields: Record<string, string>, files: string[]) {
  await page.goto("/data");
  await page.getByRole("button", { name: "New project" }).click();
  await page.locator("#pj-name").fill(name);
  await page.getByRole("radio", { name: new RegExp(`^${task}`) }).check();
  for (const [id, text] of Object.entries(fields)) await page.locator(id).fill(text);
  await page.getByRole("button", { name: "Create", exact: true }).click();
  await page.waitForURL(/\/data\/\d+/);
  await page.getByRole("button", { name: "Add images or videos" }).first().click();
  await page.locator('input[type="file"][multiple]').setInputFiles(files);
  await expect(page.getByRole("status").filter({ hasText: new RegExp(`${files.length}`) })).toBeVisible();
  await page.getByRole("button", { name: "Close" }).click();
  await page.getByRole("list", { name: "Images" }).getByRole("button").first().click();
  await page.waitForURL(/annotate\/\d+/);
  return itemUrl(page);
}
const itemUrl = (page: Page) => `/api/annotate/items/${page.url().match(/annotate\/(\d+)/)![1]}`;
const anns = async (page: Page, url: string) => (await json(page, url)).annotations;

/** The pointer in pixels of the image that ``el`` shows. */
async function pointer(page: Page, el: Locator) {
  await expect(el).toBeVisible();
  await page.waitForTimeout(500); // the view fits itself to the window
  const at = async (x: number, y: number) => { const b = (await el.boundingBox())!; return [b.x + (x * b.width) / W, b.y + (y * b.height) / H] as const; };
  return {
    at,
    click: async (x: number, y: number, options?: Parameters<Page["mouse"]["click"]>[2]) => page.mouse.click(...(await at(x, y)), options),
    drag: async (x: number, y: number, x2: number, y2: number) => {
      await page.mouse.move(...(await at(x, y))); await page.mouse.down();
      await page.mouse.move(...(await at(x2, y2)), { steps: 5 }); await page.mouse.up();
    },
  };
}

test("draw, turn, resize and undo a rotated box", async ({ page }) => {
  const url = await open(page, "Rotated box detection", "e2e rotated", { "#pj-labels": "plane" }, images);
  const p = await pointer(page, page.getByRole("application").locator("image").first());
  await p.drag(60, 60, 140, 100);
  await expect.poll(async () => (await anns(page, url))[0]?.geometry.map(Math.round)).toEqual([100, 80, 80, 40, 0]);
  const knob = (await page.getByTestId("turn-handle").boundingBox())!;
  await page.mouse.move(knob.x + knob.width / 2, knob.y + knob.height / 2);
  await page.mouse.down();
  await page.mouse.move(...(await p.at(180, 80)), { steps: 5 }); // to the right of the centre: a quarter turn
  await page.mouse.up();
  await expect.poll(async () => Math.round((await anns(page, url))[0].geometry[4])).toBe(90);
  // the box's right side now looks down: pulling it down makes the box longer and keeps the other end
  await p.drag(100, 120, 100, 140);
  await expect.poll(async () => (await anns(page, url))[0].geometry.map(Math.round)).toEqual([100, 90, 100, 40, 90]);
  await page.keyboard.press("]");
  await expect.poll(async () => Math.round((await anns(page, url))[0].geometry[4])).toBe(91);
  await page.mouse.move(...(await p.at(20, 120))); await page.mouse.down(); await page.mouse.move(...(await p.at(50, 150)), { steps: 3 });
  await page.keyboard.press("s"); // another tool while drawing: nothing is drawn, above all no upright box
  await page.mouse.up();
  await page.keyboard.press("r");
  await expect(page.getByTestId("rotated-box")).toHaveCount(1);
  for (let i = 0; i < 3; i++) await page.keyboard.press("Control+z");
  await expect.poll(async () => (await anns(page, url))[0].geometry.map(Math.round)).toEqual([100, 80, 80, 40, 0]);
});

test("one click with the smart tool makes a shape that more clicks correct", async ({ page }) => {
  const url = await open(page, "Detection / segmentation", "e2e smart", { "#pj-labels": "kite" }, images);
  const asked: { points: number[][]; shape: string }[] = [];
  await page.route("**/assist", async (route) => {
    const q = route.request().postDataJSON();
    asked.push(q);
    const n = q.points.length * 10;
    await new Promise((done) => setTimeout(done, 200));
    await route.fulfill({ json: { geometry: q.shape === "bbox" ? [50, 50, 40 + n, 40] : [50, 50, 90 + n, 50, 70, 90], score: 0.9 } });
  });
  const p = await pointer(page, page.getByRole("application").locator("image").first());
  await page.keyboard.press("s");
  await p.click(70, 65);
  await expect.poll(async () => (await anns(page, url)).map((a: { geometry: number[]; source: string }) => [a.source, ...a.geometry])).toEqual([["sam", 50, 50, 50, 40]]);
  await page.keyboard.down("Shift"); await p.click(75, 70); await page.keyboard.up("Shift");
  await expect.poll(async () => (await anns(page, url))[0].geometry).toEqual([50, 50, 60, 40]);
  await p.click(120, 120, { button: "right" });
  await expect.poll(async () => (await anns(page, url))[0].geometry).toEqual([50, 50, 70, 40]);
  expect(asked.at(-1)!.points.map((x) => x[2])).toEqual([1, 1, 0]);
  await page.keyboard.press("Control+z");
  await expect.poll(async () => (await anns(page, url))[0].geometry).toEqual([50, 50, 60, 40]);
  await page.getByLabel("What a click makes").selectOption("polygon");
  await p.click(180, 130);
  await expect.poll(async () => (await anns(page, url)).map((a: { shape_type: string }) => a.shape_type)).toEqual(["bbox", "polygon"]);
  expect(asked.at(-1)!.points).toHaveLength(1);
  await p.click(200, 40); await p.click(20, 140); // two objects, the second before the answer to the first
  await expect.poll(async () => (await anns(page, url)).length).toBe(4);
  await page.keyboard.press("Delete");
  await page.keyboard.down("Shift"); await p.click(30, 140); await page.keyboard.up("Shift"); // the shape is gone: a new one, not a change of another
  await expect.poll(async () => (await anns(page, url)).length).toBe(4);
  expect(asked.at(-1)!.points).toHaveLength(1);
});

test("type the texts of boxes one after another", async ({ page }) => {
  const url = await open(page, "Text recognition", "e2e texts", {}, images);
  const p = await pointer(page, page.getByRole("application").locator("image").first());
  await p.drag(20, 20, 100, 45);
  const field = page.getByLabel("Text", { exact: true });
  await expect(field).toBeFocused();
  await field.fill("AB 12");
  await p.drag(20, 70, 100, 95); // drawing the next box keeps what was typed
  await expect(field).toBeFocused();
  await expect(field).toHaveValue("");
  await field.fill("second");
  await field.press("Enter");
  const texts = async () => (await anns(page, url)).map((a: { shape_type: string; attributes: { text?: string } }) => [a.shape_type, a.attributes.text]);
  await expect.poll(texts).toEqual([["rotated_box", "AB 12"], ["rotated_box", "second"]]);
  await page.keyboard.press("Control+z"); // one step back is one text back
  await expect.poll(texts).toEqual([["rotated_box", "AB 12"], ["rotated_box", ""]]);
  await page.keyboard.press("Control+Shift+z");
  await expect.poll(texts).toEqual([["rotated_box", "AB 12"], ["rotated_box", "second"]]);
  await page.keyboard.press("Enter"); // nothing selected: done, next image
  await expect.poll(async () => (await json(page, url)).item.status).toBe("done");
  await page.goBack();
  await page.getByRole("link", { name: /^←/ }).click();
  await expect(page.getByTestId("ready-used")).toHaveText("2");
});

test("say that an image is normal, or outline its defect", async ({ page }) => {
  const url = await open(page, "Anomaly detection", "e2e anomaly", {}, images);
  const p = await pointer(page, page.getByRole("application").locator("image").first());
  const state = page.getByTestId("anomaly-state");
  await expect(state).toContainText("Not decided");
  await page.keyboard.press("n");
  await expect(state).toHaveText("Normal");
  await p.click(40, 40); await p.click(90, 40); await p.click(65, 90);
  await page.keyboard.press("Enter");
  await expect(state).toHaveText("Defective: 1 area outlined");
  await expect.poll(async () => (await anns(page, url)).map((a: { shape_type: string }) => a.shape_type)).toEqual(["polygon"]); // no longer normal
  await page.keyboard.press("n");
  await expect.poll(async () => (await anns(page, url)).map((a: { shape_type: string; label_id: number }) => [a.shape_type, a.label_id])).toEqual([["tag", 1]]);
});

test("give every object of a panoptic image its own segment", async ({ page }) => {
  const url = await open(page, "Panoptic segmentation", "e2e panoptic", { "#pj-labels": "kite", "#pj-stuff": "sky" }, images);
  const p = await pointer(page, page.getByTestId("mask-canvas"));
  const triangle = async (x: number, y: number) => { await p.click(x, y); await p.click(x + 40, y); await p.click(x, y + 40); await page.keyboard.press("Enter"); await page.keyboard.press("Enter"); };
  const segments = page.getByTestId("segments").locator('[data-testid^="segment-"]');
  await page.keyboard.press("1");
  await triangle(20, 20);
  await expect(segments).toHaveCount(1);
  await triangle(120, 20);
  await expect(segments).toHaveCount(2); // the next polygon is another object
  await p.click(30, 30, { button: "right" }); // the first one takes the next polygon
  await expect(page.getByTestId("segment-1")).toHaveAttribute("aria-pressed", "true");
  await triangle(20, 90);
  await expect(segments).toHaveCount(2);
  await page.keyboard.press("2"); // stuff: two areas, one segment
  await triangle(90, 90); await triangle(170, 90);
  await expect(segments).toHaveCount(3);
  const table = async () => (await anns(page, url)).map((a: { geometry: number[]; label_id: number }) => [a.geometry[0], a.label_id]).sort();
  await expect.poll(table).toEqual([[1, 1], [2, 1], [3, 2]]);
  await page.reload();
  await expect(segments).toHaveCount(3);
  await page.getByRole("button", { name: "Remove segment 2" }).click();
  await expect.poll(table).toEqual([[1, 1], [3, 2]]);
  await page.keyboard.press("Control+z");
  await expect.poll(table).toEqual([[1, 1], [2, 1], [3, 2]]);
});

test("label the objects of a video frame by frame", async ({ page }) => {
  const url = await open(page, "Video object masks", "e2e video masks", {}, [video]);
  const p = await pointer(page, page.getByTestId("mask-canvas"));
  const frames = async () => (await json(page, `${url}/mask-frames`)).frames;
  const triangle = async (x: number, y: number) => { await p.click(x, y); await p.click(x + 40, y); await p.click(x, y + 40); await page.keyboard.press("Enter"); await page.keyboard.press("Enter"); };
  await expect(page.getByRole("button", { name: /^Propagate from frame/ })).toBeDisabled();
  await triangle(20, 20);
  await page.keyboard.press("n");
  await triangle(100, 20);
  await expect(page.getByTestId("frame-state")).toHaveText("confirmed");
  await expect.poll(frames).toEqual([{ frame: 0, state: "confirmed", objects: [1, 2] }]);
  await expect(page.getByRole("button", { name: "Propagate from frame 1" })).toBeEnabled();
  await page.keyboard.press("."); // an edit is saved on the frame it was made on
  await expect(page.getByTestId("frame-state")).toHaveText("no mask");
  await page.keyboard.press("1");
  await triangle(30, 30);
  await expect(page.getByTestId("frame-state")).toHaveText("confirmed");
  await page.keyboard.press(".");
  await expect(page.getByTestId("frame-state")).toHaveText("no mask");
  await page.keyboard.press("c"); // no object is visible here
  await expect.poll(async () => (await frames()).map((f: { frame: number; objects: number[] }) => [f.frame, f.objects])).toEqual([[0, [1, 2]], [1, [1]], [2, []]]);
  await page.reload();
  await expect(page.getByTestId("n-confirmed")).toHaveText("3 confirmed");
  await expect(page.getByTestId("frame-state")).toHaveText("confirmed");
  await page.getByRole("button", { name: "Remove mask" }).click();
  await expect.poll(async () => (await frames()).length).toBe(2);
  await page.getByRole("button", { name: "Video done, next" }).click();
  await expect.poll(async () => (await json(page, url)).item.status).toBe("done");
});
