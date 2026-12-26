import { expect, test } from "@playwright/test";

test("Ctrl+K opens search, finds docs, and Escape closes it", async ({ page }) => {
  await page.goto("docs/");
  await page.locator("body").press("Control+k");
  const dialog = page.getByRole("dialog", { name: "Search documentation" });
  await expect(dialog).toBeVisible();
  const input = dialog.getByRole("searchbox", { name: "Search documentation" });
  await expect(input).toBeFocused();
  await input.fill("rejection memory");
  const results = dialog.locator("#search-results a");
  await expect(results.first()).toBeVisible();
  await expect(results.first()).toHaveAttribute("href", /\/methodos\/docs\/[a-z-]+\//);
  await expect(dialog.getByRole("status")).toContainText("result");
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
});

test("search button opens the dialog and results navigate", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Search docs/ }).click();
  const dialog = page.getByRole("dialog", { name: "Search documentation" });
  await dialog.getByRole("searchbox").fill("Prometheus");
  const first = dialog.locator("#search-results a").first();
  await expect(first).toBeVisible();
  await page.keyboard.press("ArrowDown");
  await expect(first).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/methodos\/docs\/[a-z-]+\//);
});

test("an unknown query reports no results", async ({ page }) => {
  await page.goto("docs/api/");
  await page.locator("body").press("Control+k");
  const dialog = page.getByRole("dialog", { name: "Search documentation" });
  await dialog.getByRole("searchbox").fill("zzzxqqnotaword");
  await expect(dialog.getByRole("status")).toHaveText(/No results/);
});
