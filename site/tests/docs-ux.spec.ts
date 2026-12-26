import { expect, test } from "@playwright/test";

test.describe("wide docs layout", () => {
  test.use({ viewport: { width: 1366, height: 900 } });

  test("sidebar highlights the current page", async ({ page }) => {
    await page.goto("docs/architecture/");
    const nav = page.getByRole("navigation", { name: "Documentation" });
    await expect(nav).toBeVisible();
    await expect(nav.locator('a[aria-current="page"]')).toHaveText("Architecture");
  });

  test("table of contents tracks the scroll position", async ({ page }) => {
    await page.goto("docs/api/");
    const toc = page.getByRole("navigation", { name: "On this page" });
    await expect(toc).toBeVisible();
    const links = toc.locator("a");
    await expect(links.first()).toHaveAttribute("aria-current", "true");
    const target = await links.nth(3).getAttribute("href");
    await page.locator(target!).scrollIntoViewIfNeeded();
    await page.evaluate((id) => document.querySelector(id)!.scrollIntoView({ block: "start" }), target!);
    await expect(toc.locator(`a[href="${target}"]`)).toHaveAttribute("aria-current", "true");
    await expect(toc.locator('a[aria-current="true"]')).toHaveCount(1);
  });

  test("prev and next follow the sidebar order", async ({ page }) => {
    await page.goto("docs/getting-started/");
    const pager = page.getByRole("navigation", { name: "Previous and next pages" });
    await expect(pager.locator('a[rel="prev"]')).toHaveCount(0);
    await expect(pager.locator('a[rel="next"]')).toHaveAttribute("href", "/methodos/docs/architecture/");
    await page.goto("docs/architecture/");
    await expect(pager.locator('a[rel="prev"]')).toHaveAttribute("href", "/methodos/docs/getting-started/");
  });
});

test.describe("narrow docs layout", () => {
  test.use({ viewport: { width: 375, height: 760 } });

  test("sidebar is a collapsible disclosure", async ({ page }) => {
    await page.goto("docs/api/");
    const nav = page.getByRole("navigation", { name: "Documentation" });
    await expect(nav).toBeHidden();
    await page.locator("[data-sidebar] > summary").click();
    await expect(nav).toBeVisible();
    await expect(nav.locator('a[aria-current="page"]')).toHaveText("API Reference");
  });
});

test("code blocks have a language label, copy button and focusable scroll region", async ({ page, context, browserName }) => {
  await page.goto("docs/getting-started/");
  const block = page.locator(".code-block").first();
  await expect(block.locator(".code-lang")).toHaveText("Shell");
  await expect(block.locator("pre")).toHaveAttribute("tabindex", "0");
  await expect(block.locator("pre span[style*='--shiki-light']").first()).toBeAttached();
  if (browserName === "chromium") {
    await context.grantPermissions(["clipboard-read", "clipboard-write"]);
    await block.getByRole("button", { name: "Copy" }).click();
    await expect(block.getByRole("button", { name: "Copied" })).toBeVisible();
    const copied = await page.evaluate(() => navigator.clipboard.readText());
    expect(copied).toBe('pip install "git+https://github.com/sachncs/methodos"');
  }
});
