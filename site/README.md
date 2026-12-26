# methodos · site

Product and documentation site for [methodos](https://github.com/sachncs/methodos),
deployed to GitHub Pages at `https://sachncs.github.io/methodos/`.

- **Framework:** Astro (static output, base `/methodos/`)
- **Docs:** rendered from the repository's `../docs/*.md` through a content
  collection — the Markdown is the single source of truth. The only site-only
  page is `src/guides/getting-started.md`.
- **Search:** [Pagefind](https://pagefind.app/), indexed after `astro build`.
- **Styling:** design tokens in `src/styles/global.css` (light and dark),
  docs typography in `src/styles/prose.css`, self-hosted Inter and
  JetBrains Mono via `@fontsource-variable`.

## Develop

```bash
cd site
npm install
npm run dev        # search needs a build: run `npm run build` once first
```

## Build

```bash
npm run build      # astro check && astro build && pagefind --site dist
```

## Layout

| Path | Purpose |
|---|---|
| `src/content.config.ts` | `docs` (../docs/*.md) and `guides` collections |
| `src/lib/docs.ts` | titles, groups, link rewriting (`api.md` → `/methodos/docs/api/`), code-block and table post-processing |
| `src/layouts/` | `BaseLayout` (head, theme, header/footer) and `DocsLayout` (sidebar, TOC, prev/next) |
| `src/components/` | Header, Footer, SkipLink, ThemeToggle, Search, CodeBlock, Callout, DocsSidebar, TableOfContents, PrevNext, GraphDemo, Results |
| `src/data/example-graph.json` | example `ProceduralGraph` used by the landing-page demo |
| `src/pages/sitemap.xml.ts` | sitemap generated from the real routes |

New Markdown files in `../docs/` appear automatically under “More” in the
sidebar; add their slug to `DOC_GROUPS` in `src/lib/docs.ts` to place them.

### Evaluation results

The landing page always shows the paper-reported HotpotQA numbers, labelled as
such. If `../eval/results/hotpotqa.json` exists at build time it is rendered as
a reproduction (schema documented in `src/lib/results.ts`); otherwise the page
says no reproduction has been published.

## Tests

```bash
npx playwright install chromium
npm run test:e2e           # smoke, docs, navigation, search, theme, demo, axe, overflow
npm run test:lighthouse    # Lighthouse CI: perf/a11y/best-practices/SEO >= 0.95 (median of 3)
```

Both run against `dist/` served by `test-server.mjs` on port 4325.

## Deploy

Pushing to `master` triggers `.github/workflows/pages.yml`, which builds
`site/` and publishes `site/dist/` to GitHub Pages.
