import { getCollection, type CollectionEntry } from "astro:content";
import { posix } from "node:path";
import { REPO_BLOB, url } from "./site";
import { enhanceCallouts, enhanceCodeBlocks } from "./code";

export interface DocHeading {
  depth: number;
  slug: string;
  text: string;
}

export interface DocPage {
  slug: string;
  title: string;
  description: string;
  group: string;
  /** Path of the source file relative to the repository root. */
  source: string;
  html: string;
  headings: DocHeading[];
  href: string;
}

/** Sidebar groups. Unknown docs fall into "More" so new files always render. */
export const DOC_GROUPS: { label: string; slugs: string[] }[] = [
  { label: "Start", slugs: ["getting-started", "architecture"] },
  { label: "Reference", slugs: ["api", "paper-mapping", "compatibility"] },
  { label: "Evaluate", slugs: ["evaluation"] },
  { label: "Operate", slugs: ["deployment", "operations", "production-readiness"] },
  { label: "Contribute", slugs: ["engineering", "testing"] },
];
const FALLBACK_GROUP = "More";

type Entry = CollectionEntry<"docs"> | CollectionEntry<"guides">;

function titleFrom(entry: Entry): string {
  const match = entry.body?.match(/^#\s+(.+?)\s*#*\s*$/m);
  if (match) return match[1].replace(/`/g, "").trim();
  return entry.id.replace(/[-_]+/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

function decodeEntities(text: string): string {
  return text
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&#x27;/g, "'")
    .replace(/&amp;/g, "&");
}

function descriptionFrom(html: string, fallback: string): string {
  const para = html.match(/<p>([\s\S]*?)<\/p>/);
  const text = para ? decodeEntities(para[1].replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim() : "";
  if (!text) return fallback;
  if (text.length <= 160) return text;
  const cut = text.slice(0, 157);
  return `${cut.slice(0, cut.lastIndexOf(" "))}…`;
}

/**
 * Rewrite a link found in a document under docs/ so it works on the site:
 * links to other docs become site routes, links to other repository files go
 * to GitHub, and absolute or in-page links are left alone.
 */
export function rewriteHref(href: string, known: Set<string>): string {
  if (!href || /^(?:[a-z][a-z0-9+.-]*:|#|\/\/|\/)/i.test(href)) return href;
  const [, path = "", suffix = ""] = href.match(/^([^?#]*)(.*)$/) ?? [];
  if (!path) return href;
  const candidates = [posix.normalize(posix.join("docs", path))];
  if (path.startsWith("docs/")) candidates.push(posix.normalize(path));
  for (const repoPath of candidates) {
    const doc = repoPath.match(/^docs\/([^/]+)\.md$/i);
    if (doc && known.has(doc[1].toLowerCase())) return `${url(`docs/${doc[1].toLowerCase()}/`)}${suffix}`;
  }
  const repoPath = candidates[0].replace(/^(\.\.\/)+/, "");
  return `${REPO_BLOB}/${repoPath}${suffix}`;
}

function escapeAttr(value: string): string {
  return value.replace(/&/g, "&amp;").replace(/"/g, "&quot;");
}

/** Post-process rendered Markdown HTML for the site. */
export function transformHtml(html: string, known: Set<string>): string {
  const out =
    html
      // The page layout renders the title, so drop the document's own H1.
      .replace(/^\s*<h1[^>]*>[\s\S]*?<\/h1>\s*/, "")
      .replace(/href="([^"]*)"/g, (_m, href: string) => `href="${escapeAttr(rewriteHref(decodeEntities(href), known))}"`)
      .replace(/<\/table>/g, "</table></div>")
      .replace(/<(h[2-4])[^>]*>([\s\S]*?)<\/\1>|<table>/g, labelTables());
  return enhanceCallouts(enhanceCodeBlocks(replaceTaskCheckboxes(out)));
}

/**
 * GFM task-list checkboxes render as disabled, unlabelled inputs. They are
 * status markers, not controls, so replace them with labelled glyphs.
 */
function replaceTaskCheckboxes(html: string): string {
  return html.replace(/<input\b[^>]*type="checkbox"[^>]*>/g, (input) => {
    const done = /\bchecked\b/.test(input);
    return `<span class="task-box${done ? " task-box--done" : ""}" role="img" aria-label="${done ? "Done" : "Not done"}"></span>`;
  });
}

/**
 * Wide tables scroll inside a focusable region. Each region is a landmark, so
 * it gets a unique label derived from the nearest preceding heading.
 */
function labelTables() {
  let heading = "Table";
  const used = new Map<string, number>();
  return (match: string, _tag?: string, inner?: string): string => {
    if (inner !== undefined) {
      heading = decodeEntities(inner.replace(/<[^>]+>/g, "")).trim() || heading;
      return match;
    }
    const count = (used.get(heading) ?? 0) + 1;
    used.set(heading, count);
    const label = `${heading} table${count > 1 ? ` ${count}` : ""}`;
    return `<div class="table-wrap" role="region" aria-label="${escapeAttr(label)}" tabindex="0"><table>`;
  };
}

let cache: DocPage[] | undefined;

export async function getDocs(): Promise<DocPage[]> {
  if (cache) return cache;
  const entries: { entry: Entry; source: string }[] = [
    ...(await getCollection("guides")).map((entry) => ({ entry, source: `site/src/guides/${entry.id}.md` })),
    ...(await getCollection("docs")).map((entry) => ({ entry, source: `docs/${entry.id}.md` })),
  ];
  const known = new Set(entries.map(({ entry }) => entry.id.toLowerCase()));
  const order = DOC_GROUPS.flatMap((g) => g.slugs);
  const pages = entries.map(({ entry, source }): DocPage => {
    const slug = entry.id.toLowerCase();
    const title = titleFrom(entry);
    const rawHtml = entry.rendered?.html ?? "";
    const html = transformHtml(rawHtml, known);
    const group = DOC_GROUPS.find((g) => g.slugs.includes(slug))?.label ?? FALLBACK_GROUP;
    const headings = (entry.rendered?.metadata?.headings ?? []) as DocHeading[];
    return {
      slug,
      title,
      description: descriptionFrom(html, `${title} — methodos documentation.`),
      group,
      source,
      html,
      headings: headings.filter((h) => h.depth === 2 || h.depth === 3),
      href: url(`docs/${slug}/`),
    };
  });
  const rank = (slug: string) => {
    const index = order.indexOf(slug);
    return index === -1 ? Number.MAX_SAFE_INTEGER : index;
  };
  pages.sort((a, b) => rank(a.slug) - rank(b.slug) || a.title.localeCompare(b.title));
  cache = pages;
  return pages;
}

/** Docs grouped for navigation, in sidebar order. */
export function groupDocs(pages: DocPage[]): { label: string; pages: DocPage[] }[] {
  const labels = [...DOC_GROUPS.map((g) => g.label), FALLBACK_GROUP];
  return labels
    .map((label) => ({ label, pages: pages.filter((p) => p.group === label) }))
    .filter((g) => g.pages.length > 0);
}
