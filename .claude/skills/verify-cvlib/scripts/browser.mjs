#!/usr/bin/env node
// One step in the browser of a verification run; the browser stays open between steps. Called by control.py browser RUN …
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, openSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const HELP = `control.py browser RUN COMMAND …
  open PATH                      go to a page, e.g. /data
  click TARGET                   also: check, hover, text (print it), count
  fill TARGET --value TEXT
  select TARGET --option TEXT    the first option with TEXT in its label or value
  upload TARGET --file FILE …    a file input; paths under datasets/ are those of the run's home
  press KEY                      keyboard, e.g. Enter, Escape, Control+z
  drag X Y X2 Y2                 on the picture of the annotation editor, in pixels of the picture
  wait TARGET [--has TEXT]       until it is visible (and contains TEXT); --gone: until it is not
  wait-url REGEX
  job ID                         until the job ends; fails with the end of its log
  api PATH                       print a GET answer, to see what is stored
  download TARGET --to NAME      click and keep the file with the evidence
  snapshot NAME                  accessibility tree -> NAME.aria.txt
  screenshot NAME                -> NAME.png
TARGET: --role ROLE [--name TEXT [--exact]] | --label TEXT | --testid ID | --css SELECTOR | --text TEXT
        [--in SELECTOR] looks inside it, [--nth N] takes the N-th (0 is the first)
Every command: [--timeout SECONDS] (15; job: 300)`;

const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    ...Object.fromEntries(["role", "name", "label", "testid", "css", "text", "in", "nth", "value", "option", "has", "to", "timeout"].map((k) => [k, { type: "string" }])),
    file: { type: "string", multiple: true }, exact: { type: "boolean" }, gone: { type: "boolean" }, help: { type: "boolean" },
  },
});
const [stateFile, command, ...args] = positionals;
if (o.help || !command) { console.log(HELP); process.exit(command || o.help ? 0 : 2); }

const web = join(dirname(fileURLToPath(import.meta.url)), "../../../../web/package.json");
const { chromium, expect } = createRequire(web)("@playwright/test");
const state = JSON.parse(readFileSync(stateFile, "utf8"));
const base = `http://127.0.0.1:${state.port}`;
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

async function start() {
  const program = [process.env.CHROMIUM, chromium.executablePath(), "/opt/pw-browsers/chromium"].find((p) => p && existsSync(p));
  if (!program) throw new Error("no Chromium: npx playwright install chromium, in web/");
  const profile = join(state.home, "browser");
  mkdirSync(profile, { recursive: true });
  const log = openSync(join(state.evidence, "browser.log"), "w");
  const p = spawn(program, ["--headless=new", "--no-sandbox", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
    "--window-size=1500,1000", "--lang=en-US", "about:blank"], { detached: true, stdio: ["ignore", log, log] });
  p.unref();
  state.browser = p.pid;
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 100 && !existsSync(portFile); i++) await sleep(100);
  await sleep(200);
  state.cdp = Number(readFileSync(portFile, "utf8").split("\n")[0]);
  writeFileSync(stateFile, JSON.stringify(state, null, 1));
  const browser = await chromium.connectOverCDP(`http://127.0.0.1:${state.cdp}`);
  const page = browser.contexts()[0].pages()[0];
  await page.addInitScript(() => { localStorage.setItem("cvlib.lang", "en"); localStorage.setItem("cvlib.tour.done", "1"); });
  await page.goto(`${base}/?token=${state.token}`); // as the app window does: leaves a cookie
  await page.getByRole("navigation").first().waitFor();
  await browser.close(); // only the connection
}

const timeout = 1000 * Number(o.timeout ?? (command === "job" ? 300 : 15));
const errors = [];
let page;

function target() {
  const from = o.in ? page.locator(o.in) : page;
  const l = o.role ? from.getByRole(o.role, { name: o.name, exact: o.exact }) : o.label ? from.getByLabel(o.label, { exact: o.exact })
    : o.testid ? from.getByTestId(o.testid) : o.css ? from.locator(o.css) : o.text ? from.getByText(o.text, { exact: o.exact }) : null;
  if (!l) throw new Error("say what: --role, --label, --testid, --css or --text");
  return o.nth === undefined ? l : l.nth(Number(o.nth));
}
const answer = async (path) => {
  const r = await page.request.get(base + path);
  if (!r.ok()) throw new Error(`${path}: HTTP ${r.status()} ${(await r.text()).slice(0, 500)}`);
  return r.text();
};
const kept = (name) => {
  const f = join(state.evidence, name);
  if (existsSync(f)) throw new Error(`${f} exists: evidence is never overwritten`);
  mkdirSync(dirname(f), { recursive: true });
  return f;
};

const commands = {
  open: () => page.goto(base + args[0]),
  click: () => target().click({ timeout }),
  check: () => target().check({ timeout }),
  hover: () => target().hover({ timeout }),
  text: () => target().innerText({ timeout }),
  count: () => target().count(),
  fill: () => target().fill(o.value, { timeout }),
  press: () => page.keyboard.press(args[0]),
  "wait-url": () => page.waitForURL(new RegExp(args[0]), { timeout }),
  api: () => answer(args[0]),
  select: async () => {
    const box = target();
    const option = box.locator("option", { hasText: o.option }).or(box.locator(`option[value*="${o.option}"]`)).first();
    await option.waitFor({ state: "attached", timeout });
    await box.selectOption(await option.getAttribute("value") ?? await option.innerText(), { timeout });
  },
  upload: () => target().setInputFiles(o.file.map((f) => (f.startsWith("datasets/") ? join(state.home, f) : f)), { timeout }),
  wait: async () => {
    if (o.gone) return expect(target()).toHaveCount(0, { timeout });
    await expect(target().first()).toBeVisible({ timeout });
    if (o.has) await expect(target().first()).toContainText(o.has, { timeout });
    return target().first().evaluate((e) => e.innerText ?? ""); // a shape has none
  },
  drag: async () => {
    const item = page.url().match(/annotate\/(\d+)/)?.[1];
    if (!item) throw new Error("open a picture in the annotation editor first");
    const { width, height } = JSON.parse(await answer(`/api/annotate/items/${item}`)).item;
    const image = page.getByRole("application").locator("image").first();
    await image.waitFor({ timeout });
    let b, last; // the view fits itself to the window: wait until it stands still
    do { last = JSON.stringify(b); await sleep(250); b = await image.boundingBox(); } while (JSON.stringify(b) !== last);
    const at = (x, y) => [b.x + (x * b.width) / width, b.y + (y * b.height) / height];
    const [x, y, x2, y2] = args.map(Number);
    await page.mouse.move(...at(x, y)); await page.mouse.down();
    await page.mouse.move(...at(x2, y2), { steps: 6 }); await page.mouse.up();
  },
  job: async () => {
    for (const end = Date.now() + timeout; ; await sleep(1000)) {
      const { status } = JSON.parse(await answer(`/api/jobs/${args[0]}`));
      if (status === "done") return status;
      if (["failed", "cancelled"].includes(status) || Date.now() > end) throw new Error(`job ${args[0]} is ${status}\n${(await answer(`/api/jobs/${args[0]}/log`)).slice(-3000)}`);
    }
  },
  download: async () => {
    const f = kept(o.to);
    const [r] = await Promise.all([page.waitForEvent("download", { timeout }), target().click({ timeout })]);
    await r.saveAs(f);
    return `${f} (${r.suggestedFilename()})`;
  },
  snapshot: async () => {
    const f = kept(`${args[0]}.aria.txt`);
    writeFileSync(f, `${page.url()}\n${await page.locator("body").ariaSnapshot()}\n`);
    return f;
  },
  screenshot: async () => { const f = kept(`${args[0]}.png`); await page.screenshot({ path: f }); return f; },
};

if (command === "start") { await start(); process.exit(0); }
if (!commands[command]) { console.error(HELP); process.exit(2); }
const browser = await chromium.connectOverCDP(`http://127.0.0.1:${state.cdp}`);
page = browser.contexts()[0].pages().at(-1);
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("dialog", (d) => { console.log(`the browser asked: ${d.message()} (accepted)`); void d.accept(); });
let result, failure;
try {
  result = await commands[command]();
  if (!["api", "job", "text", "count", "snapshot"].includes(command)) await sleep(300); // errors that the step causes
} catch (e) { failure = String(e.message ?? e); }
const said = typeof result === "string" || typeof result === "number" ? String(result) : undefined;
appendFileSync(join(state.evidence, "steps.jsonl"), JSON.stringify({ at: new Date().toTimeString().slice(0, 8), browser: process.argv.slice(3), url: page.url().replace(base, ""), result: said?.slice(0, 4000), failure, errors }) + "\n");
if (said !== undefined) console.log(said);
console.log(`[${page.url().replace(base, "") || "/"}]`);
for (const e of errors) console.error(`BROWSER ERROR: ${e}`);
if (failure) console.error(`FAILED: ${failure}`);
process.exit(failure || errors.length ? 1 : 0); // without closing: the browser goes on
