import { expect, test, type Page } from "@playwright/test";

/**
 * Expected neighbourhoods were produced by methodos's own `neighborhood()`
 * on src/data/example-graph.json (nodes reachable within h directed hops;
 * edges with both endpoints inside).
 */
const expected: Record<number, Record<string, { nodes: string[]; edges: number }>> = {
  1: {
    start: { nodes: ["decompose", "search", "start"], edges: 3 },
    search: { nodes: ["answer", "lookup", "refine_query", "search"], edges: 4 },
    answer: { nodes: ["answer"], edges: 0 },
  },
  2: {
    start: { nodes: ["answer", "decompose", "lookup", "refine_query", "search", "start"], edges: 7 },
    search: { nodes: ["answer", "lookup", "refine_query", "search", "verify"], edges: 6 },
    refine_query: { nodes: ["lookup", "refine_query", "verify"], edges: 2 },
  },
  3: {
    start: { nodes: ["answer", "decompose", "lookup", "refine_query", "search", "start", "verify"], edges: 9 },
    refine_query: { nodes: ["answer", "lookup", "refine_query", "verify"], edges: 3 },
  },
};

async function visibleNeighbourhood(page: Page) {
  const svg = page.locator(".graph:visible");
  const nodes = await svg.locator(".node:not(.is-out)").evaluateAll((els) =>
    els.map((el) => (el as HTMLElement).dataset.node ?? "").sort(),
  );
  const edges = await svg.locator(".edge.is-on").count();
  return { nodes, edges };
}

for (const width of [1280, 375]) {
  test.describe(`graph demo at ${width}px`, () => {
    test.use({ viewport: { width, height: 900 } });

    test("selecting nodes and radii matches methodos's neighbourhood extraction", async ({ page }) => {
      await page.goto("/");
      const demo = page.locator("[data-graph-demo]");
      await demo.scrollIntoViewIfNeeded();
      for (const [h, cases] of Object.entries(expected)) {
        await demo.locator(`input[data-hops][value="${h}"]`).check({ force: true });
        for (const [node, want] of Object.entries(cases)) {
          await demo.locator(`.graph:visible [data-node="${node}"]`).click();
          expect(await visibleNeighbourhood(page), `h=${h} ${node}`).toEqual(want);
          await expect(demo.locator("[data-current]")).toHaveText(node);
          await expect(demo.locator("[data-edge-list] > li")).toHaveCount(want.edges);
        }
      }
    });
  });
}

test("graph nodes are keyboard operable and expose state", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  const search = page.locator('.graph:visible [data-node="search"]');
  await expect(search).toHaveAttribute("role", "button");
  await search.focus();
  await page.keyboard.press("Enter");
  await expect(search).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("[data-summary]")).toContainText("5 of 7 nodes and 6 of 9 edges");
  const firstEdge = page.locator("[data-edge-list] > li").first();
  await expect(firstEdge.locator("dt")).toHaveText(["condition", "guidance", "pitfalls"]);
  await page.keyboard.press("Tab");
  await expect(page.locator('.graph:visible [data-node="lookup"]')).toBeFocused();
  await page.keyboard.press(" ");
  await expect(page.locator("[data-current]")).toHaveText("lookup");
});

test("hovering previews a neighbourhood without changing the selection", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/");
  await page.locator('.graph:visible [data-node="verify"]').hover();
  await expect(page.locator('.graph:visible [data-node="verify"]')).toHaveClass(/is-current/);
  await expect(page.locator("[data-current]")).toHaveText("start");
  await page.mouse.move(0, 0);
  await expect(page.locator('.graph:visible [data-node="start"]')).toHaveClass(/is-current/);
});
