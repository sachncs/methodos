import { expect, test } from "@playwright/test";
import { existsSync } from "node:fs";
import { join } from "node:path";

const hasReproduction = existsSync(join(process.cwd(), "..", "eval", "results", "hotpotqa.json"));

test("paper numbers are shown and labelled as paper-reported", async ({ page }) => {
  await page.goto("/");
  const paper = page.locator("#results article").first();
  await expect(paper).toContainText("Paper-reported · not reproduced by this package");
  const rows = paper.locator("tbody tr");
  await expect(rows.nth(0)).toContainText("66.30");
  await expect(rows.nth(0)).toContainText("78.79");
  await expect(rows.nth(1)).toContainText("58.80");
  await expect(rows.nth(1)).toContainText("71.21");
  await expect(paper.locator('a[href="https://arxiv.org/abs/2609.09153"]')).toBeVisible();
  await expect(paper).toContainText("This package has not reproduced them.");
});

test("reproduction card reflects eval/results/hotpotqa.json", async ({ page }) => {
  await page.goto("/");
  const repro = page.locator("#results article").nth(1);
  if (hasReproduction) {
    await expect(repro.locator("table")).toBeVisible();
    await expect(repro).toContainText("95% CI");
  } else {
    await expect(repro).toContainText("No reproduction published yet.");
    await expect(repro.getByRole("link", { name: /evaluation guide/ })).toHaveAttribute("href", "/methodos/docs/evaluation/");
  }
});
