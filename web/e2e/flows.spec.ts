import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect } from "@playwright/test";

import { jobDone, json, test } from "./base";

test.describe.configure({ mode: "serial" });

let poseJob = 0;

test("annotate an image, save, and find it again after reopening", async ({ page }) => {
  await page.goto("/data");
  await page.getByRole("button", { name: "New project" }).click();
  await page.locator("#pj-name").fill("e2e boxes");
  await page.locator("#pj-labels").fill("kite, other");
  await page.getByRole("button", { name: "Create", exact: true }).click();
  await page.waitForURL(/\/data\/\d+/); // the new project opens
  await page.getByRole("button", { name: "Add images or videos" }).first().click();
  const home = process.env.E2E_HOME ?? "e2e-home";
  const set = JSON.parse(readFileSync(`${home}/datasets/synthetic_action/pose/train.json`, "utf8"));
  const image = set.images[0];
  await page.locator('input[type="file"][multiple]').setInputFiles(`${home}/datasets/synthetic_action/pose/${image.file_name}`);
  await expect(page.getByRole("status").filter({ hasText: /1/ })).toBeVisible();
  await page.getByRole("button", { name: "Close" }).click();
  await page.getByRole("list", { name: "Images" }).getByRole("button").first().click();

  const canvas = page.getByRole("application");
  await expect(canvas.locator("image").first()).toBeVisible();
  await page.waitForTimeout(500); // the view fits itself to the window
  const img = await canvas.locator("image").first().boundingBox();
  const k = img!.width / image.width;
  const [x, y, w, h] = [40, 30, 90, 70];
  await page.mouse.move(img!.x + x * k, img!.y + y * k);
  await page.mouse.down();
  await page.mouse.move(img!.x + (x + w) * k, img!.y + (y + h) * k, { steps: 5 });
  await page.mouse.up();
  const url = `/api/annotate/items/${page.url().match(/annotate\/(\d+)/)![1]}`;
  await expect.poll(async () => (await json(page, url)).annotations.length).toBe(1);
  const saved = (await json(page, url)).annotations;
  [x, y, w, h].forEach((v, i) => expect(Math.abs(saved[0].geometry[i] - v)).toBeLessThan(1.5));

  await page.reload();
  await expect(canvas.locator("rect").first()).toBeVisible();
  const box = await canvas.locator("rect").first().boundingBox();
  expect(Math.abs(box!.x - (img!.x + x * k))).toBeLessThan(3);
  expect(Math.abs(box!.width - w * k)).toBeLessThan(5);
  await page.keyboard.press("Enter"); // done
  await expect.poll(async () => (await json(page, url)).item.status).toBe("done");
  expect((await json(page, url)).annotations[0].geometry).toEqual(saved[0].geometry);
});

test("queue a training job and read its results", async ({ page }) => {
  await page.goto("/experiments");
  await page.getByRole("button", { name: "New experiment" }).first().click();
  const dialog = page.getByRole("dialog");
  await dialog.locator("#nj-recipe").selectOption({ label: await dialog.locator("#nj-recipe option", { hasText: "pose_tcn_action_synthetic_smoke" }).innerText() });
  await dialog.locator("#nj-name").fill("e2e action model");
  await dialog.locator('button[type="submit"]').click();
  await page.waitForURL(/\/experiments\/\d+/);
  const id = Number(page.url().match(/experiments\/(\d+)/)![1]);
  await jobDone(page, id);
  await page.reload();
  const metrics = page.getByTestId("cls-metrics");
  await expect(metrics).toBeVisible();
  await expect(metrics).toContainText("Top-1");
  // side by side with a published model: another metric and other data, so nothing is ranked
  await page.goto("/experiments");
  await page.getByRole("checkbox", { name: new RegExp(`#${id}$`) }).check();
  await page.getByRole("button", { name: "Compare selected (1)" }).click();
  await expect(page.getByRole("link", { name: `#${id} e2e action model` })).toBeVisible();
  await page.getByLabel("Add a published model").selectOption("resnet50_imagenet");
  const fair = page.getByRole("region", { name: "Can they be compared?" });
  await expect(fair).toContainText("different metrics");
  await expect(page.getByText("★ is the best")).toBeVisible();
  const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("link", { name: "Export Markdown" }).click()]);
  expect(file.suggestedFilename()).toBe("comparison.md");
});

test("track poses, and see the recognised actions as they are exported", async ({ page }) => {
  await page.goto("/pipelines/edit/e2e-poses");
  await page.getByRole("button", { name: "Check", exact: true }).click();
  await expect(page.getByTestId("pipeline-status")).toHaveText(/Checked/i, { timeout: 60_000 });
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await page.getByRole("dialog").locator('button[type="submit"]').click();
  await page.waitForURL(/\/tracking\/\d+/);
  poseJob = Number(page.url().match(/tracking\/(\d+)/)![1]);
  await jobDone(page, poseJob);
  await page.reload();

  // the points on the screen are those of the file: smoothed, and as estimated
  await page.locator('[data-testid^="track-"]:not([data-testid="track-canvas"])').first().click();
  const table = page.getByTestId("pose-table");
  await expect(table).toBeVisible();
  const track = Number((await page.getByTestId("pose-track").innerText()).slice(1));
  for (let i = 0; i < 6; i++) await page.getByRole("button", { name: "Next frame" }).click();
  const frame = Number((await page.getByTestId("frame-number").innerText()).match(/\d+/)![0]);
  const text = await (await page.request.get(`/api/jobs/${poseJob}/files/outputs/poses.jsonl`)).text();
  const row = text.trim().split("\n").map((l) => JSON.parse(l)).find((r) => r.frame === frame).keypoints.find((o: { track_id: number }) => o.track_id === track);
  const shown = () => page.getByTestId("pose-kpt-0").locator("td").allInnerTexts();
  await expect.poll(shown).toEqual([row.keypoints[0].name, row.keypoints[0].x.toFixed(2), row.keypoints[0].y.toFixed(2), row.keypoints[0].score.toFixed(3)]);
  await page.getByTestId("raw-points").check();
  await expect.poll(async () => (await shown())[1]).toBe(row.keypoints_raw[0].x.toFixed(2));

  await page.getByTestId("act-recognise").click();
  await expect(page.locator("#act-model")).toContainText("e2e action model");
  await page.getByTestId("act-queue").click();
  await expect(page.getByRole("dialog").getByRole("status")).toBeVisible();
  const action = Number((await page.getByRole("dialog").getByRole("status").innerText()).match(/#(\d+)/)![1]);
  await page.getByRole("dialog").getByRole("button", { name: "Close" }).last().click();
  await jobDone(page, action);

  await expect(page.getByTestId("action-segments")).toBeVisible();
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByTestId("act-jsonl").click()]);
  const exported = readFileSync(await download.path(), "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const mine = exported.find((r) => r.track_id === track);
  await expect(page.getByTestId("action-segments").locator("tbody tr")).toHaveCount(mine.segments.length);
  for (const [i, s] of mine.segments.entries()) {
    const line = page.getByTestId("action-segments").locator("tbody tr").nth(i);
    await expect(line).toContainText(s.action ?? "Unknown");
    await expect(line).toContainText(`${s.start_frame}`);
    await expect(line).toContainText(`${s.end_frame}`);
  }
});

test("two people label the actions of one video, and one version is settled", async ({ page }) => {
  const post = async (url: string, data: unknown) => { const r = await page.request.post(`/api/annotate${url}`, { data }); expect(r.ok(), await r.text()).toBeTruthy(); return r.json(); };
  const project = await post("/projects", { name: "e2e actions", task: "action", labels: ["wave", "jump"], dataset: "default" });
  const id = project.datasets[0].id;
  await page.goto(`/data/${id}`);
  await page.getByTestId("act-pose-jobs").getByRole("button", { name: /^Add/ }).first().click();
  const row = page.getByTestId("act-sources").locator("tbody tr").first();
  await expect(row).toBeVisible();
  await page.getByRole("button", { name: "Assign…" }).click();
  await page.getByRole("textbox", { name: "Who", exact: true }).fill("Ann");
  await page.getByRole("button", { name: "Assign", exact: true }).click();
  await expect(page.getByRole("status").filter({ hasText: "Ann: 1" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(row).toContainText("Ann");

  const other = (await post(`/datasets/${id}/second`, { share: 1, assignee: "Bo" })).id;
  const [source] = (await json(page, `/api/annotate/datasets/${id}/actions`)).sources;
  const [first] = (await (await page.request.get(`/api/jobs/${source.job_id}/files/outputs/poses.jsonl`)).text()).trim().split("\n").map((l) => JSON.parse(l)).filter((r) => r.sequence === source.sequence && r.keypoints?.length);
  const track = first.keypoints[0].track_id, from = first.frame;
  for (const [d, label] of [[id, 1], [other, 2]]) await post(`/datasets/${d}/actions/segments`, { job_id: source.job_id, node: source.node, sequence: source.sequence, track_id: track, start_frame: from, end_frame: from + 5, label_id: label });
  for (const d of [other, id]) {
    await page.goto(`/data/${d}`);
    await expect(page.getByTestId("people")).toContainText("0/1");
    await page.getByRole("checkbox", { name: /is finished/ }).click(); // checked when the server says so
    await expect(page.getByTestId("people")).toContainText("1/1");
  }
  await page.getByRole("button", { name: "Agreement…" }).click();
  await page.getByRole("link", { name: /Decide whose labels count/ }).click();
  await expect(page.getByTestId("answer-first")).toContainText("wave");
  await expect(page.getByTestId("answer-second")).toContainText("jump");
  await page.keyboard.press("2");
  await page.keyboard.press("Enter");
  await expect(page.getByText("1 of 1 decided")).toBeVisible();
  const over = await json(page, `/api/annotate/datasets/${id}/actions`);
  expect(over.classes.map((c: { segments: number }) => c.segments)).toEqual([0, 1]);
});

test("correct a point of a tracked object in the video", async ({ page }) => {
  await page.goto(`/tracking/${poseJob}`);
  await page.getByRole("button", { name: "Send to annotation" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Send", exact: true }).click();
  await page.getByRole("link", { name: "Open in the annotation editor" }).click();
  await page.getByTestId("kpt-canvas").waitFor();
  await page.getByRole("button", { name: "to review ▶" }).click(); // the first frame with predictions
  const circle = page.getByTestId("kpt-point-0-0").locator("circle").first();
  await expect(circle).toBeVisible();
  await page.waitForURL(/frame=\d+/);
  const [, item, frame] = page.url().match(/annotate\/(\d+).*frame=(\d+)/)!;
  const url = `/api/annotate/items/${item}?frame=${frame}`;
  const before = (await json(page, url)).annotations[0].attributes.keypoints;
  const c = (await circle.boundingBox())!;
  await page.mouse.move(c.x + c.width / 2, c.y + c.height / 2);
  await page.mouse.down();
  await page.mouse.move(c.x + c.width / 2 + 24, c.y + c.height / 2 + 16, { steps: 4 });
  await page.mouse.up();
  await page.keyboard.press("."); // stepping to the next frame saves this one
  await expect.poll(async () => (await json(page, url)).annotations[0].attributes.kp_state?.[0]).toBe("manual");
  const after = (await json(page, url)).annotations[0].attributes.keypoints;
  expect(after[0]).toBeGreaterThan(before[0]);
  expect(after[1]).toBeGreaterThan(before[1]);
  await page.goto(`/annotate/${item}?frame=${frame}`);
  await expect(circle).toBeVisible();
  expect((await json(page, url)).annotations[0].attributes.keypoints).toEqual(after);
});

test("watch a video file as a live picture and stop it", async ({ page }) => {
  await page.goto("/live");
  await page.getByRole("radio", { name: "Video file" }).click();
  const home = process.env.E2E_HOME ?? "e2e-home";
  await page.getByTestId("live-upload").setInputFiles(`${home}/datasets/synthetic_action/videos/action-000.mp4`);
  await expect(page.locator("#live-file")).toHaveValue(/\.mp4$/);
  await page.getByLabel("Start over when it ends").check();
  await page.locator("#live-recipe").selectOption("builtin/recipes/yolox_synthetic_smoke.yaml");
  await page.getByRole("button", { name: "Start", exact: true }).click();
  const picture = page.getByTestId("live-picture");
  await expect(picture).toBeVisible({ timeout: 60_000 });
  await expect.poll(() => picture.evaluate((e: HTMLImageElement) => e.naturalWidth)).toBeGreaterThan(0);
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.getByTestId("live-list").getByText("stopped")).toBeVisible();
  await page.getByRole("button", { name: /^Remove/ }).click();
  await expect(page.getByText(/No streams yet/)).toBeVisible();
});

test("use a module of one's own in the model editor", async ({ page }) => {
  await page.goto("/editor");
  const own = page.getByRole("region", { name: "My modules" });
  await own.getByRole("button", { name: "Add a Python file or folder" }).click();
  await own.getByRole("textbox").fill(fileURLToPath(new URL("../../examples/own_modules/blocks.py", import.meta.url)));
  await own.getByRole("button", { name: "Add", exact: true }).click();
  await own.getByRole("button", { name: /DownBlock/ }).click();
  await expect(page.locator(".react-flow__node", { hasText: "DownBlock" })).toBeVisible();
  await page.getByLabel("out_channels").fill("32");
  await page.getByLabel("out_channels").press("Enter");
  await own.getByRole("button", { name: /ChannelGate/ }).click();
  await expect(page.locator(".react-flow__node", { hasText: "ChannelGate" })).toContainText("32×/2");
  page.on("dialog", (d) => void d.accept());
  await own.getByRole("button", { name: "Remove blocks" }).click();
  await expect(own.getByText("Add a .py file with your nn.Module classes.")).toBeVisible();
  await expect(own.getByRole("alert")).toHaveCount(0);
});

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
