import type { APIRoute } from "astro";
import { getDocs } from "../lib/docs";
import { SITE_URL, url } from "../lib/site";

/** sitemap.xml generated from the actual routes, so it never drifts. */
export const GET: APIRoute = async () => {
  const paths = [url(), url("docs/"), ...(await getDocs()).map((page) => page.href)];
  const body = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...paths.map((path) => `  <url><loc>${new URL(path, SITE_URL).href}</loc></url>`),
    "</urlset>",
    "",
  ].join("\n");
  return new Response(body, { headers: { "Content-Type": "application/xml; charset=utf-8" } });
};
