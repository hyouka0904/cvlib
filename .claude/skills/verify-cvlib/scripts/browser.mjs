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
  back                           the browser's back button
  click TARGET                   also: check, uncheck, hover, count
  text TARGET [--has TEXT]       print it; waits until it contains TEXT
  fill TARGET --value TEXT; \\n in it starts a new line
  select TARGET --option TEXT    the first option with TEXT in its label or value
  upload TARGET --file FILE …    a file input; paths under datasets/ are those of the run's home
  press KEY …                    keyboard, e.g. Enter, Escape, Control+z
  drag X Y X2 Y2                 on the picture of the annotation editor, in pixels of the picture
  click-at X Y [X Y …]           clicks there, one after another; [--button right] [--hold Shift]
  drag-by TARGET DX DY           take hold of something and move it, in pixels of the window
  wheel DY TARGET                turn the mouse wheel over it
  wait TARGET [--has TEXT]       until it is visible (and contains TEXT); --gone: until it is not
  wait-url REGEX
  job ID                         until the job ends; fails with the end of its log
  api PATH                       print a GET answer, to see what is stored. --get a.*.b picks a part of it; --is JSON
                                 waits until that is equal (numbers may be 0.5 off, or --within N), --has TEXT until the
                                 answer contains TEXT
  download TARGET --to NAME      click and keep the file with the evidence
  snapshot NAME                  accessibility tree -> NAME.aria.txt
  screenshot NAME                -> NAME.png
TARGET: --role ROLE [--name TEXT [--exact]] | --label TEXT | --testid ID | --css SELECTOR | --text TEXT
        [--in SELECTOR] looks inside it, [--nth N] takes the N-th (0 is the first)
Every command: [--timeout SECONDS] (15; job: 900), [--who NAME] in the browser of another person (its own window and settings)`;

const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    ...Object.fromEntries(["role", "name", "label", "testid", "css", "text", "in", "nth", "value", "option", "has", "to", "timeout", "get", "is", "button", "hold", "who", "within"].map((k) => [k, { type: "string" }])),
    file: { type: "string", multiple: true }, exact: { type: "boolean" }, gone: { type: "boolean" }, help: { type: "boolean" },
  },
});
const [stateFile, command, ...args] = positionals;
if (o.help || !command) { console.log(HELP); process.exit(command || o.help ? 0 : 2); }

const web = join(dirname(fileURLToPath(import.meta.url)), "../../../../web/package.json");
const { chromium, expect } = createRequire(web)("@playwright/test");
const state = JSON.parse(readFileSync(stateFile, "utf8"));
const base = `http://127.0.0.1:${state.port}`;
const placed = (x) => (Array.isArray(x) ? x.map(placed) : typeof x === "string" ? x.replaceAll("{home}", state.home.replaceAll("\\", "/")) : x);
args.splice(0, args.length, ...args.map(placed));
for (const k of Object.keys(o)) o[k] = placed(o[k]);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

async function start(who) {
  const program = [process.env.CHROMIUM, chromium.executablePath(), "/opt/pw-browsers/chromium"].find((p) => p && existsSync(p));
  if (!program) throw new Error("no Chromium: npx playwright install chromium, in web/");
  const profile = join(state.home, `browser-${who}`);
  mkdirSync(profile, { recursive: true });
  const log = openSync(join(state.evidence, `browser-${who}.log`), "w");
  const p = spawn(program, ["--headless=new", "--no-sandbox", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--enable-unsafe-swiftshader", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
    "--window-size=1500,1000", "--lang=en-US", "about:blank"], { detached: true, windowsHide: true, stdio: ["ignore", log, log] });
  p.unref();
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 300 && !existsSync(portFile); i++) await sleep(100);
  await sleep(200);
  (state.browsers ??= {})[who] = { pid: p.pid, cdp: Number(readFileSync(portFile, "utf8").split("\n")[0]) };
  writeFileSync(stateFile, JSON.stringify(state, null, 1));
  const browser = await chromium.connectOverCDP(`http://127.0.0.1:${state.browsers[who].cdp}`);
  const context = browser.contexts()[0];
  const page = context.pages()[0] ?? await context.waitForEvent("page"); // a slow browser answers before it has its tab
  await page.addInitScript(() => { localStorage.setItem("cvlib.lang", "en"); localStorage.setItem("cvlib.tour.done", "1"); });
  await page.goto(`${base}/?token=${state.token}`); // as the app window does: leaves a cookie
  await page.getByRole("navigation").first().waitFor();
  await browser.close(); // only the connection
}

const timeout = 1000 * Number(o.timeout ?? (command === "job" ? 900 : 15));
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

/** Try until ``get`` gives an accepted value; an error shows the last one. */
async function until(get, good, what) {
  for (const end = Date.now() + timeout; ; await sleep(200)) {
    const got = await get();
    if (good(got)) return got;
    if (Date.now() > end) throw new Error(`not ${what}, but: ${String(got).slice(0, 1500)}`);
  }
}
const pick = (value, path) => path.reduce((v, k) => v?.[k], value);
function part(value, path) {
  const star = path.indexOf("*");
  if (star < 0) return pick(value, path);
  return (pick(value, path.slice(0, star)) ?? []).map((v) => part(v, path.slice(star + 1)));
}
/** Equal, where numbers may differ by --within (0.5): a drag ends on a pixel of the window, not of the picture. */
const same = (a, b) => {
  if (typeof a === "number" && typeof b === "number") return Math.abs(a - b) <= Number(o.within ?? 0.5);
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return a === b;
  const keys = Object.keys(a);
  return Array.isArray(a) === Array.isArray(b) && keys.length === Object.keys(b).length && keys.every((k) => k in b && same(a[k], b[k]));
};

/** From pixels of the picture in an annotation editor to pixels of the window. */
async function picture() {
  const item = page.url().match(/annotate\/(\d+)/)?.[1];
  if (!item) throw new Error("open a picture in the annotation editor first");
  const { width, height } = JSON.parse(await answer(`/api/annotate/items/${item}`)).item;
  const image = page.getByTestId("mask-canvas").or(page.getByRole("application").locator("image")).or(page.getByTestId("kpt-canvas")).first();
  await image.waitFor({ timeout });
  let b, last; // the view fits itself to the window: wait until it stands still
  do { last = JSON.stringify(b); await sleep(250); b = await image.boundingBox(); } while (JSON.stringify(b) !== last);
  return (x, y) => [b.x + (x * b.width) / width, b.y + (y * b.height) / height];
}

const commands = {
  open: () => page.goto(base + args[0]),
  back: () => page.goBack(),
  click: () => target().click({ timeout }),
  check: () => target().check({ timeout }),
  hover: () => target().hover({ timeout }),
  uncheck: () => target().uncheck({ timeout }),
  text: () => (o.has ? until(() => target().first().innerText({ timeout }), (x) => x.includes(o.has), `"${o.has}"`) : target().innerText({ timeout })),
  count: () => target().count(),
  fill: () => target().fill(o.value.replaceAll("\\n", "\n"), { timeout }),
  press: async () => { for (const k of args) { await page.keyboard.press(k); await sleep(100); } },
  "wait-url": () => page.waitForURL(new RegExp(args[0]), { timeout }),
  api: () => until(async () => {
    const text = await answer(args[0]);
    return o.get ? JSON.stringify(part(JSON.parse(text), o.get.split("."))) : text;
  }, (x) => (!o.has || x.includes(o.has)) && (!o.is || same(JSON.parse(x ?? "null"), JSON.parse(o.is))), o.is ?? o.has),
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
    const at = await picture();
    const [x, y, x2, y2] = args.map(Number);
    await page.mouse.move(...at(x, y)); await page.mouse.down();
    await page.mouse.move(...at(x2, y2), { steps: 6 }); await page.mouse.up();
  },
  "click-at": async () => {
    const at = await picture();
    if (o.hold) await page.keyboard.down(o.hold);
    for (let i = 0; i < args.length; i += 2) { await page.mouse.click(...at(Number(args[i]), Number(args[i + 1])), { button: o.button }); await sleep(100); }
    if (o.hold) await page.keyboard.up(o.hold);
  },
  "drag-by": async () => {
    await target().waitFor({ timeout });
    const b = await target().boundingBox(), [x, y] = [b.x + b.width / 2, b.y + b.height / 2];
    await page.mouse.move(x, y); await page.mouse.down();
    await page.mouse.move(x + Number(args[0]), y + Number(args[1]), { steps: 6 }); await page.mouse.up();
  },
  wheel: async () => { await target().hover({ timeout }); await page.mouse.wheel(0, Number(args[0])); },
  job: async () => {
    for (const end = Date.now() + timeout; ; await sleep(1000)) {
      const { status, error } = JSON.parse(await answer(`/api/jobs/${args[0]}`));
      if (status === "done") return status;
      if (["failed", "cancelled"].includes(status) || Date.now() > end) throw new Error(`job ${args[0]} is ${status}: ${error}\n${(await answer(`/api/jobs/${args[0]}/log`)).slice(-3000)}`);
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

const who = o.who ?? "me";
if (command === "start") { await start(who); process.exit(0); }
if (!commands[command]) { console.error(HELP); process.exit(2); }
if (!state.browsers?.[who]) await start(who);
const browser = await chromium.connectOverCDP(`http://127.0.0.1:${state.browsers[who].cdp}`);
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
