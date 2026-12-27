import { execFileSync } from "node:child_process";
import { expect, test as playwright, type Page } from "@playwright/test";

const python = process.env.E2E_PYTHON ?? (process.platform === "win32" ? "..\\.venv\\Scripts\\python.exe" : "../.venv/bin/python");
/** The answers a page got, against the types it reads them with (tests/answers.py, as in the server's own tests). */
const checkAnswers = (lines: string[]) => execFileSync(python, ["../tests/answers.py"], { input: lines.join("\n"), encoding: "utf-8", maxBuffer: 1 << 26 });

/** Marks an answer that a test makes up instead of the server. */
export const MADE_UP = { "x-made-up": "1" };

// every page starts in English without the guided tour, and must not log an error (a refused save, 409, is one
// the browser reports by itself)
export const test = playwright.extend<{ page: Page }>({
  page: async ({ page }, use) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => { if (m.type() === "error" && !m.text().includes("status of 409")) errors.push(m.text()); });
    const answers = new Map<string, Promise<string>>(); // the newest answer of every address
    page.on("response", (r) => {
      if (!r.url().includes("/api/") || !r.headers()["content-type"]?.includes("json") || r.headers()["x-made-up"]) return;
      const at = { method: r.request().method(), url: new URL(r.url()).pathname + new URL(r.url()).search, status: r.status() };
      answers.set(`${at.method} ${at.url}`, r.text().then((body) => JSON.stringify({ ...at, body }), () => ""));
    });
    await page.addInitScript(() => { localStorage.setItem("cvlib.lang", "en"); localStorage.setItem("cvlib.tour.done", "1"); });
    await use(page);
    // the text of an answer whose page was left may never come
    const late = new Promise<string>((done) => setTimeout(() => done(""), 2000));
    const got = await Promise.all([...answers.values()].map((a) => Promise.race([a, late])));
    expect(checkAnswers(got.filter(Boolean)), "answers of the server").toBe("");
    expect(errors, "errors in the browser").toEqual([]);
  },
});
export const json = async (page: Page, url: string) => {
  const r = await page.request.get(url);
  expect(r.ok(), `${url}: ${r.status()}`).toBeTruthy();
  return r.json();
};

/** Wait for a job to end well; a failure shows the end of its log. */
export async function jobDone(page: Page, id: number) {
  await expect(async () => {
    const { status } = await json(page, `/api/jobs/${id}`);
    if (status === "failed" || status === "cancelled") {
      const log = await (await page.request.get(`/api/jobs/${id}/log`)).text();
      throw Object.assign(new Error(`job ${id} ${status}: ${log.slice(-3000)}`), { ended: true });
    }
    expect(status).toBe("done");
  }).toPass({ timeout: 200_000, intervals: [1000] });
}
