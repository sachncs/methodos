import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("landing page states what methodos is and how to install it", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle("methodos — self-evolving procedural graphs for LLM agents");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Self-evolving procedural graphs for LLM agents.");
  await expect(page.getByRole("img", { name: "Procedural graph" })).toBeVisible();
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute("href", "https://sachncs.github.io/methodos/");
  await expect(page.locator('meta[property="og:image"]')).toHaveAttribute("content", "https://sachncs.github.io/methodos/og.png");
  await expect(page.locator('meta[name="twitter:card"]')).toHaveAttribute("content", "summary_large_image");
  const hero = page.locator(".hero");
  await expect(hero.locator("pre")).toHaveText('pip install "git+https://github.com/sachncs/methodos"');
  await expect(hero.getByRole("button", { name: "Copy" })).toBeVisible();
  await expect(hero.getByRole("link", { name: /Get started/ })).toHaveAttribute("href", "/methodos/docs/getting-started/");
  await expect(hero.getByRole("link", { name: /View on GitHub/ })).toHaveAttribute("href", "https://github.com/sachncs/methodos");
});

test("landing page makes no false claims", async ({ page }) => {
  await page.goto("/");
  const text = (await page.locator("main").innerText()).replace(/\s+/g, " ");
  expect(text).not.toMatch(/pip install methodos(?![\[\w])/);
  expect(text).not.toMatch(/\b(locate|guide|refine)\(graph\)/);
  expect(text).not.toContain("PGAdapter(...)");
});

test("the example imports only the public API", async ({ page }) => {
  await page.goto("/");
  const code = await page.locator("#example pre").innerText();
  const imported = code.match(/from methodos import \(([\s\S]*?)\)/)?.[1] ?? "";
  const names = imported.split(",").map((n) => n.trim()).filter(Boolean);
  const publicApi = [
    "AgentState", "Attribute", "Edge", "Edit", "EditAddEdge", "EditAddNode", "EditDeleteEdge", "EditDeleteNode",
    "EditUpdateAttr", "GuidanceCache", "LLMClient", "LiteLLMClient", "Node", "PGAdapter", "ProceduralGraph",
    "Relation", "Solver",
  ];
  expect(names.length).toBeGreaterThan(3);
  for (const name of names) expect(publicApi).toContain(name);
  expect(code).toContain("asyncio.run(main())");
});

test("landmarks, sections and resource links are present", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("banner")).toBeVisible();
  await expect(page.getByRole("main")).toBeVisible();
  await expect(page.getByRole("contentinfo")).toBeVisible();
  for (const id of ["how-it-works", "evolution", "example", "when", "resources"]) {
    await expect(page.locator(`#${id}`)).toHaveCount(1);
  }
  const resources = page.locator("#resources");
  for (const file of ["CHANGELOG.md", "SECURITY.md", "CONTRIBUTING.md"]) {
    await expect(resources.locator(`a[href="https://github.com/sachncs/methodos/blob/master/${file}"]`)).toHaveCount(1);
  }
  await expect(page.locator('a[href*="/methodosdocs/"]')).toHaveCount(0);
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
  expect((await page.request.get("og.png")).status()).toBe(200);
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
