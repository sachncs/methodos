import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";

/**
 * `docs` renders the repository's ../docs/*.md files directly, so the
 * Markdown stays the single source of truth. `guides` holds the few pages that
 * exist only on the site (currently the getting-started walkthrough).
 */
export const collections = {
  docs: defineCollection({ loader: glob({ pattern: "*.md", base: "../docs" }) }),
  guides: defineCollection({ loader: glob({ pattern: "*.md", base: "./src/guides" }) }),
};
