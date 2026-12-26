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
/** A project of whole-image classes with four pictures. */
async function project(page: Page, name: string) {
  const p = await post(page, "/api/annotate/projects", { name, task: "classify", tags: ["cat", "dog"], dataset: "default" });
  const id = p.datasets[0].id;
  await page.goto(`/data/${id}`);
  await page.getByRole("button", { name: "Add images or videos" }).first().click();
  await page.locator('input[type="file"][multiple]').setInputFiles(files);
  await expect(page.getByRole("status").filter({ hasText: "4" })).toBeVisible();
  await page.getByRole("button", { name: "Close" }).click();
  return id as number;
}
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
