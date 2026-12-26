import { expect, test as playwright, type Page } from "@playwright/test";

// every page starts in English without the guided tour, and must not log an error (a refused save, 409, is one
// the browser reports by itself)
export const test = playwright.extend<{ page: Page }>({
  page: async ({ page }, use) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => { if (m.type() === "error" && !m.text().includes("status of 409")) errors.push(m.text()); });
    await page.addInitScript(() => { localStorage.setItem("cvlib.lang", "en"); localStorage.setItem("cvlib.tour.done", "1"); });
    await use(page);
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
