import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://sachncs.github.io",
  base: "/methodos/",
  output: "static",
  trailingSlash: "always",
  redirects: {
    // Routes from the previous hand-written docs pages.
    "/docs/production/": "/methodos/docs/deployment/",
  },
  markdown: {
    syntaxHighlight: "shiki",
    shikiConfig: {
      themes: { light: "github-light-default", dark: "github-dark-default" },
      defaultColor: false,
      wrap: false,
    },
  },
});
