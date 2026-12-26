import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { readdirSync } from "node:fs";
import { join } from "node:path";

/** Every built route: home, docs index, every doc, and the 404 page. */
const docSlugs = [
  "getting-started",
  ...readdirSync(join(process.cwd(), "..", "docs"))
    .filter((f) => f.endsWith(".md"))
    .map((f) => f.replace(/\.md$/, "").toLowerCase()),
];
const routes = ["", "docs/", ...docSlugs.map((s) => `docs/${s}/`), "404.html"];

async function axe(page: Page) {
  const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"]).analyze();
  return results.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(" | ")}`);
}

for (const scheme of ["light", "dark"] as const) {
  test.describe(`axe (${scheme})`, () => {
    test.use({ colorScheme: scheme });
    for (const route of routes) {
      test(`/${route} has no violations`, async ({ page }) => {
        await page.goto(route);
        await expect(page.locator("html")).toHaveAttribute("data-theme", scheme);
        expect(await axe(page)).toEqual([]);
      });
    }

    test("open search dialog has no violations", async ({ page }) => {
      await page.goto("docs/");
      await page.locator("body").press("Control+k");
      await page.getByRole("searchbox").fill("graph");
      await expect(page.locator("#search-results a").first()).toBeVisible();
      expect(await axe(page)).toEqual([]);
    });

    test("graph demo in every radius has no violations", async ({ page }) => {
      await page.goto("/");
      for (const h of ["1", "3"]) {
        await page.locator(`input[data-hops][value="${h}"]`).check({ force: true });
        await page.locator('.graph:visible [data-node="search"]').click();
        expect(await axe(page)).toEqual([]);
      }
    });
  });
}

test.describe("375px viewport", () => {
  test.use({ viewport: { width: 375, height: 812 } });

  for (const route of routes) {
    test(`/${route} does not overflow horizontally`, async ({ page }) => {
      await page.goto(route);
      const { scrollWidth, clientWidth, wide } = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        clientWidth: document.documentElement.clientWidth,
        wide: [...document.querySelectorAll("body *")]
          .filter((el) => el.getBoundingClientRect().right > document.documentElement.clientWidth + 1)
          .filter((el) => !el.closest("pre, .table-wrap, .visually-hidden, .skip-link, dialog"))
          .slice(0, 5)
          .map((el) => `${el.tagName.toLowerCase()}.${el.className}`),
      }));
      expect(wide, "elements extending past the viewport").toEqual([]);
      expect(scrollWidth).toBeLessThanOrEqual(clientWidth);
    });
  }

  test("open mobile menu has no violations", async ({ page }) => {
    await page.goto("docs/api/");
    await page.getByRole("button", { name: "Menu" }).click();
    expect(await axe(page)).toEqual([]);
  });

  test("interactive targets are at least 24px (WCAG 2.2 target size)", async ({ page }) => {
    for (const route of ["", "docs/getting-started/"]) {
      await page.goto(route);
      const small = await page.evaluate(() =>
        [...document.querySelectorAll<HTMLElement>("header a, header button, footer a, .code-block button, main .button, .prev-next a, summary")]
          .filter((el) => el.offsetParent !== null)
          .map((el) => ({ el, r: el.getBoundingClientRect() }))
          .filter(({ r }) => r.width < 24 || r.height < 24)
          .map(({ el }) => el.outerHTML.slice(0, 80)),
      );
      expect(small, route).toEqual([]);
    }
  });
});

test("keyboard: skip link, then header controls in order", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/");
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Skip to content" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "methodos home" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Search docs" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Dark theme" })).toBeFocused();
  await page.keyboard.press("Tab");
  const menu = page.getByRole("button", { name: "Menu" });
  await expect(menu).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("navigation", { name: "Mobile" }).getByRole("link").first()).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(menu).toBeFocused();
  await expect(menu).toHaveAttribute("aria-expanded", "false");
});

test("search opens from the keyboard shortcut on every page type", async ({ page }) => {
  for (const route of ["", "docs/", "docs/api/", "404.html"]) {
    await page.goto(route);
    await page.locator("body").press("Control+k");
    await expect(page.getByRole("dialog", { name: "Search documentation" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog", { name: "Search documentation" })).toBeHidden();
  }
});
