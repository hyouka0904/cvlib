// From the first steps to a finished training, an ablation and the checks before a start; no trained model is needed.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect } from "@playwright/test";

import { jobDone, json, test } from "./base";

test.describe.configure({ mode: "serial" });

test("follow the first steps with the practice data", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Use practice data" }).click();
  await expect(page.getByRole("heading", { name: /Practice shapes/ })).toBeVisible();
  await page.getByRole("button", { name: "Train on it" }).click();
  await expect(page.getByRole("dialog")).toContainText("yolox_synthetic_smoke");
  await page.keyboard.press("Escape");
  await page.goto("/");
  await page.getByRole("button", { name: "Hide", exact: true }).click();
  await expect(page.getByText("From data to a comparison")).toHaveCount(0);
  await page.goto("/settings");
  await page.getByRole("button", { name: "Show the first steps" }).click();
  await expect(page.getByRole("heading", { name: "First steps" })).toBeVisible();
});

test("train an experiment of one's own, and an action model with a loss of one's own", async ({ page }) => {
  const add = async (file: string) => {
    await page.goto("/components");
    await page.getByRole("button", { name: "Add a Python file or folder" }).click();
    await page.getByRole("textbox", { name: "Python file or folder" }).fill(fileURLToPath(new URL(`../../examples/own_training/${file}`, import.meta.url)));
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await expect(page.getByRole("button", { name: `Remove ${file.replace(".py", "")}` })).toBeVisible({ timeout: 60_000 });
  };
  await add("losses.py");
  await add("curves.py");
  await page.getByRole("listitem").filter({ hasText: "Blobs" }).getByRole("button", { name: "Make a recipe" }).click();
  await page.getByLabel("Name of the recipe").fill(`blobs-${Date.now()}`);
  await page.getByRole("button", { name: "Make", exact: true }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.locator("#nj-recipe")).toHaveValue(/blobs-/);
  await dialog.locator("#nj-ov").fill("train.steps=60\ntrain.eval_steps=30");
  await dialog.locator('button[type="submit"]').click(); // tried first, then queued
  await page.waitForURL(/\/experiments\/\d+/, { timeout: 90_000 });
  await jobDone(page, Number(page.url().match(/experiments\/(\d+)/)![1]));
  await page.reload();
  await expect(page.getByTestId("report-psnr")).toHaveText(/\d/);
  await expect(page.getByRole("link", { name: "blobs.csv" })).toBeVisible();
  const picture = page.getByRole("list", { name: "Pictures" }).getByRole("img").first();
  await picture.scrollIntoViewIfNeeded(); // loaded when it is seen
  await expect.poll(() => picture.evaluate((x: HTMLImageElement) => x.naturalWidth)).toBeGreaterThan(0);

  // the same pictures, laid out for a paper
  await page.getByRole("button", { name: "Analyse…" }).click();
  await dialog.getByRole("radio", { name: /Pictures side by side/ }).click();
  await dialog.locator("#an-count").fill("2");
  await dialog.getByRole("button", { name: "Queue", exact: true }).click();
  await expect(page.getByRole("heading", { name: /-pictures/ })).toBeVisible();
  await jobDone(page, Number(page.url().match(/experiments\/(\d+)/)![1]));
  await page.reload();
  await page.getByRole("button", { name: /^Make a figure/ }).click();
  await dialog.getByLabel("Label of blobs").or(dialog.getByLabel(/^Label of blobs-/)).first().fill("Ours");
  await expect(dialog.getByTestId("figure-preview")).toBeVisible();
  const [figure] = await Promise.all([page.waitForEvent("download"), dialog.getByRole("button", { name: "Save PDF" }).click()]);
  expect(readFileSync(await figure.path()).subarray(0, 4).toString()).toBe("%PDF");

  await page.goto("/experiments?new=builtin%2Frecipes%2Fpose_tcn_action_synthetic_smoke.yaml");
  await dialog.getByRole("button", { name: "+ Add a loss of my own" }).click();
  await dialog.getByLabel("Function 2").selectOption("losses.focal");
  await dialog.getByLabel("Arguments 2").fill("gamme: 2");
  await dialog.getByRole("button", { name: "Try one batch" }).click();
  await expect(dialog.getByTestId("trial")).toContainText("no argument 'gamme'", { timeout: 60_000 });
  await expect(dialog.locator('button[type="submit"]')).toHaveText("Queue it anyway");
  await dialog.getByLabel("Arguments 2").fill("gamma: 2");
  await dialog.getByRole("button", { name: "Try one batch" }).click();
  await expect(dialog.getByTestId("trial")).toContainText("One batch went through", { timeout: 60_000 });

  await page.goto("/components"); // the tests before this one expect an empty list
  page.on("dialog", (d) => void d.accept());
  for (const name of ["losses", "curves"]) await page.getByRole("button", { name: `Remove ${name}` }).click();
  await expect(page.getByText("Add a .py file with your nn.Module classes.")).toBeVisible();
});

test("queue an ablation with several seeds and read its table", async ({ page }) => {
  await page.goto("/experiments");
  await page.getByRole("button", { name: "New experiment" }).first().click();
  const dialog = page.getByRole("dialog");
  await dialog.locator("#nj-recipe").selectOption({ label: await dialog.locator("#nj-recipe option", { hasText: "pose_tcn_action_synthetic_smoke" }).innerText() });
  await dialog.getByRole("radio", { name: "Seeds and ablation" }).click();
  await dialog.locator("#st-name").fill("e2e ablation");
  await dialog.locator("#st-seeds").fill("3");
  await dialog.locator("#st-set").fill("schedule.epochs=1");
  await dialog.locator("#st-more").fill("low lr: optim.lr=0.00001");
  await dialog.getByRole("button", { name: "Check" }).click();
  await expect(dialog.getByTestId("study-plan")).toContainText("2 variants × 3 seeds = 6 trainings");
  await dialog.getByRole("button", { name: "Queue 6 trainings" }).click();
  await page.waitForURL(/\/studies\/\d+/);
  const id = Number(page.url().match(/studies\/(\d+)/)![1]);
  await expect.poll(async () => (await json(page, `/api/studies/${id}`)).finished, { timeout: 200_000, intervals: [1000] }).toBe(true);
  const rows = page.getByTestId("study-table").locator("tbody tr");
  await expect(rows).toHaveCount(2);
  await expect(rows.first()).toContainText("3/3");
  await expect(rows.first()).toContainText("±");
  await expect(page.getByRole("figure")).toBeVisible();
  const tex = await page.request.get(`/api/studies/${id}/export?format=tex`);
  expect(await tex.text()).toContain("\\begin{tabular}");
  await page.getByRole("link", { name: "Training curves" }).click(); // the same clips, one by one
  await expect(page.getByTestId("samples").getByRole("row").nth(1)).toContainText(/[01]\.0000/);
  await page.goto("/experiments");
  await expect(page.getByTestId("studies")).toContainText("e2e ablation");
});

test("look at the input, the data and the speed of a training before it starts", async ({ page }) => {
  const open = async () => {
    await page.goto("/experiments");
    await page.getByRole("button", { name: "New experiment" }).first().click();
    const dialog = page.getByRole("dialog");
    await dialog.locator("#nj-recipe").selectOption({ label: await dialog.locator("#nj-recipe option", { hasText: "pose_tcn_action_synthetic_smoke" }).innerText() });
    return dialog;
  };
  const dialog = await open();
  await dialog.getByRole("button", { name: "Preview input" }).click();
  await expect(dialog.getByTestId("preview")).toContainText("What goes into the model", { timeout: 60_000 });
  await dialog.getByRole("button", { name: "Measure speed" }).click();
  await page.waitForURL(/\/experiments\/\d+/);
  await expect(page.getByTestId("bottleneck")).toContainText("takes the most time", { timeout: 120_000 });
  await jobDone(page, Number(page.url().match(/experiments\/(\d+)/)![1]));

  await page.goto("/");
  await page.getByRole("button", { name: "Use practice data" }).click(); // the same data set as before
  await page.waitForURL(/\/data\/\d+/);
  await page.getByRole("button", { name: "Explore data" }).click();
  await expect(page.getByRole("dialog").getByLabel("What tells pictures apart")).toBeVisible();
  await page.getByRole("dialog").getByRole("button", { name: "Queue", exact: true }).click();
  await page.waitForURL(/\/experiments\/\d+/);
  await expect(page.getByRole("heading", { name: "What is in the data" })).toBeVisible({ timeout: 120_000 });
});
