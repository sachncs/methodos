import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("product page exposes the primary journey", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle("methodos — procedural memory for agents");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByRole("img", { name: "Procedural graph" })).toBeVisible();
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute("href", "https://sachncs.github.io/methodos/");
  await expect(page.locator('meta[property="og:title"]')).toHaveAttribute("content", /methodos/);
  await expect(page.getByRole("link", { name: "Read the docs" }).first()).toHaveAttribute("href", "/methodos/docs/");
  await expect(page.locator('a[href*="/methodosdocs/"]')).toHaveCount(0);
  await page.getByRole("link", { name: "See how it works" }).click();
  await expect(page.locator("#loop")).toBeInViewport();
});

test("landmarks and primary links are present", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("banner")).toBeVisible();
  await expect(page.getByRole("main")).toBeVisible();
  await expect(page.getByRole("contentinfo")).toBeVisible();
  await expect(page.locator(".desktop-nav a", { hasText: "Docs" })).toHaveAttribute("href", "/methodos/docs/");
  await expect(page.locator("#start")).toHaveCount(1);
  await expect(page.locator('a[href*="/methodosdocs/"]')).toHaveCount(0);
});

test("the install command is the real one", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("main")).toContainText('pip install "git+https://github.com/sachncs/methodos"');
});

test("documentation routes respond", async ({ page }) => {
  for (const route of ["docs/", "docs/getting-started/", "docs/api/", "docs/engineering/", "docs/evaluation/"]) {
    const response = await page.goto(route);
    expect(response?.status()).toBe(200);
    await expect(page).toHaveTitle(/ — methodos$/);
    await expect(page.getByRole("main")).toBeVisible();
  }
});

for (const route of ["/", "docs/", "docs/api/", "docs/paper-mapping/", "docs/getting-started/", "404.html"]) {
  test(`axe reports no violations on ${route}`, async ({ page }) => {
    await page.goto(route);
    const results = await new AxeBuilder({ page }).analyze();
    expect(results.violations).toEqual([]);
  });
}

test("branded not-found route and crawl files", async ({ page }) => {
  const missing = await page.goto("does-not-exist/");
  expect(missing?.status()).toBe(404);
  await expect(page).toHaveTitle("Page not found — methodos");
  await expect(page.getByRole("heading", { name: "This path doesn’t exist." })).toBeVisible();
  await expect(page.getByRole("link", { name: "Back to methodos" })).toHaveAttribute("href", "/methodos/");
  expect((await page.request.get("robots.txt")).status()).toBe(200);
  expect((await page.request.get("sitemap.xml")).status()).toBe(200);
});

test("not-found page does not overflow horizontally at 375px", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto("404.html");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});

test("not-found graphic stays visually stable", async ({ page }) => {
  await page.goto("404.html");
  await expect(page.locator(".orb")).toHaveScreenshot("not-found-orb.png", {
    animations: "disabled",
    maxDiffPixelRatio: 0.05,
  });
});

test("product composition stays visually stable", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator(".visual")).toHaveScreenshot("product-visual.png", {
    animations: "disabled",
    maxDiffPixelRatio: 0.05,
  });
});
