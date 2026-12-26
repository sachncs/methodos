import { expect, test } from "@playwright/test";
import { readdirSync } from "node:fs";
import { join } from "node:path";

/** Every ../docs/*.md file must have a route on the site. */
const markdownSlugs = readdirSync(join(process.cwd(), "..", "docs"))
  .filter((file) => file.endsWith(".md"))
  .map((file) => file.replace(/\.md$/, "").toLowerCase());
const docSlugs = ["getting-started", ...markdownSlugs];

test("every markdown document is rendered with a single h1", async ({ page }) => {
  for (const slug of docSlugs) {
    const response = await page.goto(`docs/${slug}/`);
    expect(response?.status(), slug).toBe(200);
    await expect(page.locator("main h1")).toHaveCount(1);
    await expect(page).toHaveTitle(/ — methodos$/);
    await expect(page.locator('main a[href$=".md"]:not([href^="http"])')).toHaveCount(0);
  }
});

test("the docs index links to every guide", async ({ page }) => {
  await page.goto("docs/");
  for (const slug of docSlugs) {
    await expect(page.locator(`main a[href="/methodos/docs/${slug}/"]`).first()).toBeVisible();
  }
});

test("internal links on documentation pages resolve", async ({ page, request }) => {
  const seen = new Set<string>();
  for (const slug of ["", ...docSlugs]) {
    await page.goto(`docs/${slug ? `${slug}/` : ""}`);
    const hrefs = await page.$$eval("a[href^='/methodos/']", (links) => links.map((a) => a.getAttribute("href") ?? ""));
    for (const href of hrefs) seen.add(href.split("#")[0]);
  }
  for (const href of seen) {
    const response = await request.get(href);
    expect(response.status(), href).toBe(200);
  }
});

test("old production route redirects to deployment", async ({ page }) => {
  await page.goto("docs/production/");
  await expect(page).toHaveURL(/\/methodos\/docs\/deployment\/$/);
});

test("sitemap lists the documentation routes", async ({ request }) => {
  const body = await (await request.get("sitemap.xml")).text();
  for (const slug of docSlugs) expect(body).toContain(`https://sachncs.github.io/methodos/docs/${slug}/`);
});
