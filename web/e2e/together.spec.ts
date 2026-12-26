// Several people on one dataset: two windows with the same item, sharing out the work, comparing and settling.
import { readFileSync } from "node:fs";
import { expect, type Page } from "@playwright/test";

import { json, test } from "./base";

const home = process.env.E2E_HOME ?? "e2e-home";
const set = JSON.parse(readFileSync(`${home}/datasets/synthetic_action/pose/train.json`, "utf8"));
const files: string[] = set.images.slice(0, 4).map((x: { file_name: string }) => `${home}/datasets/synthetic_action/pose/${x.file_name}`);

const post = async (page: Page, url: string, data: unknown) => {
  const r = await page.request.post(url, { data });
  expect(r.ok(), `${url}: ${await r.text()}`).toBeTruthy();
  return r.json();
};
const upload = async (page: Page, id: number, paths: string[]) => {
  for (const p of paths) {
    const r = await page.request.post(`/api/annotate/datasets/${id}/upload`, { multipart: { files: { name: p.split("/").pop()!, mimeType: "image/png", buffer: readFileSync(p) } } });
    expect(r.ok(), await r.text()).toBeTruthy();
  }
};
/** A project of whole-image classes with four pictures. */
async function project(page: Page, name: string) {
  const p = await post(page, "/api/annotate/projects", { name, task: "classify", tags: ["cat", "dog"], dataset: "default" });
  const id = p.datasets[0].id as number;
  await upload(page, id, files);
  return id;
}
/** Give the first items these classes (1 cat, 2 dog) and finish them. */
const label = async (page: Page, id: number, classes: number[]) => {
  const list = await items(page, id);
  for (const [i, c] of classes.entries()) {
    const r = await page.request.put(`/api/annotate/items/${list[i].id}/annotations`, { data: { annotations: [{ shape_type: "tag", geometry: [], label_id: c }], status: "done" } });
    expect(r.ok(), await r.text()).toBeTruthy();
  }
};
const items = async (page: Page, id: number) => (await json(page, `/api/annotate/datasets/${id}/items`)).items;
const classOf = async (page: Page, item: number) => (await json(page, `/api/annotate/items/${item}`)).annotations.map((a: { label_id: number }) => a.label_id);

test("a save over somebody else's change asks whose labels stay", async ({ page, context }) => {
  const id = await project(page, "e2e together");
  const [first] = await items(page, id);
  await page.goto(`/annotate/${first.id}`);
  await expect(page.getByRole("radio", { name: /cat/ })).toBeVisible();
  const other = await context.newPage();
  await other.addInitScript(() => { localStorage.setItem("cvlib.annotator", "小明"); localStorage.setItem("cvlib.lang", "en"); });
  const open = async () => { await other.goto(`/annotate/${first.id}`); await expect(other.getByRole("radio", { name: /cat/ })).toBeVisible(); };
  await open();
  await other.keyboard.press("2");
  await expect.poll(() => classOf(page, first.id)).toEqual([2]);

  await page.keyboard.press("1"); // made from the image without a class
  const ask = page.getByRole("dialog", { name: "Changed by somebody else" });
  await expect(ask).toContainText("小明");
  expect(await classOf(page, first.id)).toEqual([2]);
  await ask.getByRole("button", { name: "Load theirs" }).click();
  await expect(ask).toBeHidden();
  await page.keyboard.press("1"); // on top of theirs: no question
  await expect.poll(() => classOf(page, first.id)).toEqual([1]);

  await other.keyboard.press("1"); // 2 was theirs, so this is an edit of an old version
  await other.getByRole("dialog").getByRole("button", { name: "Keep mine" }).click();
  await expect(other.getByRole("dialog")).toBeHidden();
  await other.close();
});

test("two datasets of a project go into one training", async ({ page }) => {
  const id = await project(page, "e2e across");
  await label(page, id, [1, 2]);
  const { project_id } = await json(page, `/api/annotate/datasets/${id}`);
  const more = (await post(page, `/api/annotate/projects/${project_id}/datasets`, { name: "more" })).id;
  await upload(page, more, files.slice(0, 3));
  await label(page, more, [1, 2, 2]);
  await page.route("**/snapshots/*/train", (r) => r.fulfill({ status: 201, json: { id: 999, name: "x", warnings: [] } }));
  await page.goto(`/data/${id}`);
  await page.getByRole("button", { name: "Train on it" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByTestId("also")).toContainText("3 finished");
  await dialog.getByRole("checkbox", { name: /more/ }).check();
  await dialog.getByRole("button", { name: /queue/i }).click();
  await expect(dialog.getByRole("status")).toContainText("#999");
  const [snap] = (await json(page, `/api/annotate/datasets/${id}`)).snapshots;
  expect(snap.counts.datasets).toEqual([id, more]);
  expect(snap.counts.train.images + snap.counts.val.images).toBe(5);
  await page.keyboard.press("Escape");
  await expect(page.getByText("(2 datasets)")).toBeVisible();
});
