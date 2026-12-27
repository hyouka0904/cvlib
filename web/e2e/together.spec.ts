// Several people on one dataset: two windows with the same item, sharing out the work, comparing and settling.
import { readFileSync } from "node:fs";
import { expect, type Page } from "@playwright/test";

import { json, test, MADE_UP } from "./base";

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
  await page.route("**/snapshots/*/train", (r) => r.fulfill({ status: 201, headers: MADE_UP, json: { id: 999, name: "x", warnings: [] } }));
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

/** A second person's dataset with the same files. */
const second = async (page: Page, id: number) => (await post(page, `/api/annotate/datasets/${id}/second`, { share: 1, assignee: "Bo" })).id as number;

test("two people's classes are settled one by one", async ({ page }) => {
  const id = await project(page, "e2e settle classes");
  await label(page, id, [1, 1, 2]);
  const other = await second(page, id);
  await label(page, other, [1, 2, 1]);
  await page.goto(`/data/${id}`);
  await page.getByRole("button", { name: "Agreement…" }).click();
  await expect(page.getByTestId("agreement")).toContainText("2 files differ");
  await page.getByRole("link", { name: /Decide whose labels count/ }).click();
  await expect(page.getByText("0 of 2 decided")).toBeVisible();
  await expect(page.getByTestId("answer-first")).toHaveText("cat");
  await expect(page.getByTestId("answer-second")).toHaveText("dog");
  await page.keyboard.press("2");
  await expect(page.getByText("1 of 2 decided")).toBeVisible();
  const mine = await items(page, id);
  expect(await classOf(page, mine[1].id)).toEqual([2]);
  await expect(page.getByTestId("answer-first")).toHaveText("dog");
  await page.getByRole("button", { name: /Use these labels/ }).first().click();
  await expect(page.getByText("2 of 2 decided")).toBeVisible();
  expect(await classOf(page, mine[2].id)).toEqual([2]);
  expect((await items(page, id)).map((x: { status: string }) => x.status)).toEqual(["done", "reviewed", "reviewed", "unlabeled"]);
  await page.getByTestId("settle-files").getByRole("button").first().click();
  await page.getByRole("button", { name: "Take the decision back" }).click();
  await expect(page.getByText("1 of 2 decided")).toBeVisible();
  expect(await classOf(page, mine[1].id)).toEqual([1]);
});

test("boxes of two people are settled object by object", async ({ page }) => {
  const p = await post(page, "/api/annotate/projects", { name: "e2e settle boxes", task: "detect", labels: ["car", "bus"], dataset: "default" });
  const id = p.datasets[0].id;
  await upload(page, id, files.slice(0, 1));
  const other = await second(page, id);
  const box = (x: number, label_id = 1) => ({ shape_type: "bbox", geometry: [x, 5, 12, 12], label_id });
  for (const [d, list] of [[id, [box(2), box(20), box(40)]], [other, [box(2), box(20, 2)]]] as const) {
    const [it] = await items(page, d);
    expect((await page.request.put(`/api/annotate/items/${it.id}/annotations`, { data: { annotations: list, status: "done" } })).ok()).toBeTruthy();
  }
  await page.goto(`/data/${id}/settle/${other}`);
  const rows = page.getByTestId("settle-rows").getByRole("listitem");
  await expect(rows).toHaveCount(2);
  await expect(page.getByText("Same in both and kept: 1.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Save and next" })).toBeDisabled();
  await page.keyboard.press("2"); // the second one says bus
  await page.keyboard.press("0"); // and has no third box
  await page.keyboard.press("Enter");
  await expect(page.getByText("1 of 1 decided")).toBeVisible();
  const [it] = await items(page, id);
  expect(await classOf(page, it.id)).toEqual([1, 2]);
});

test("a fixed test part stays out of every training", async ({ page }) => {
  const id = await project(page, "e2e split");
  await label(page, id, [1, 2, 1, 2]);
  const [kept] = await items(page, id);
  await page.goto(`/data/${id}`);
  await page.getByRole("button", { name: "Change…" }).click();
  await page.getByLabel("Items whose name contains").fill(kept.name);
  await expect(page.getByText("1 items", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Apply" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Changed 1 item" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("split")).toContainText("Test1Automatic3");
  await page.route("**/snapshots/*/train", (r) => r.fulfill({ status: 201, headers: MADE_UP, json: { id: 999, name: "x", warnings: [] } }));
  await page.getByRole("button", { name: "Train on it" }).click();
  await expect(page.getByTestId("fixed")).toContainText("1 for the test");
  await page.getByRole("dialog").getByRole("button", { name: /queue/i }).click();
  await expect(page.getByRole("dialog").getByRole("status")).toContainText("#999");
  const [snap] = (await json(page, `/api/annotate/datasets/${id}`)).snapshots;
  expect([snap.counts.train.images + snap.counts.val.images, snap.counts.test.images]).toEqual([3, 1]);
});

test("what the model is least sure of comes first", async ({ page }) => {
  const id = await project(page, "e2e unsure");
  const list = await items(page, id);
  for (const [i, confidence] of [0.9, 0.55, 0.7].entries()) {
    const r = await page.request.put(`/api/annotate/items/${list[i].id}/annotations`, { data: { annotations: [{ shape_type: "tag", geometry: [], label_id: 1, status: "pending", source: "model", confidence }] } });
    expect(r.ok(), await r.text()).toBeTruthy();
  }
  await page.goto(`/data/${id}`);
  await page.getByRole("radio", { name: /least sure/i }).click();
  await expect(page.getByText("45% unsure")).toBeVisible();
  await page.getByText("45% unsure").click();
  await expect(page).toHaveURL(new RegExp(`/annotate/${list[1].id}`));
});

test("a stretch of a video gets its class", async ({ page }) => {
  const p = await post(page, "/api/annotate/projects", { name: "e2e cuts", task: "video", tags: ["run", "jump"], dataset: "default" });
  const id = p.datasets[0].id;
  await upload(page, id, [`${home}/datasets/synthetic_action/videos/action-000.mp4`]);
  const [it] = await items(page, id);
  await page.goto(`/annotate/${it.id}`);
  await expect(page.getByTestId("cuts-lane")).toBeVisible();
  await page.keyboard.press("i");
  await expect(page.getByTestId("cut-mark")).toBeVisible();
  for (let i = 0; i < 6; i++) await page.getByRole("button", { name: /next frame/i }).click();
  await page.keyboard.press("2");
  await expect(page.getByTestId("cuts-lane").getByRole("button", { name: "jump 1–7" })).toBeVisible();
  await expect.poll(async () => (await json(page, `/api/annotate/items/${it.id}`)).annotations.map((a: { geometry: number[]; label_id: number }) => [a.geometry, a.label_id])).toEqual([[[0, 6], 2]]);
});
