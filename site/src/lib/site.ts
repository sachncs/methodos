/** Site-wide constants shared by layouts and components. */
export const SITE_URL = "https://sachncs.github.io";
export const BASE = import.meta.env.BASE_URL.endsWith("/")
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;
export const REPO = "https://github.com/sachncs/methodos";
export const REPO_BLOB = `${REPO}/blob/master`;
export const SITE_NAME = "methodos";

/** Prefix a site-relative path (no leading slash) with the deploy base. */
export function url(path = ""): string {
  return `${BASE}${path.replace(/^\/+/, "")}`;
}
