/** Shared markup helpers for highlighted code blocks. */

const LANGUAGE_LABELS: Record<string, string> = {
  bash: "Shell",
  sh: "Shell",
  shell: "Shell",
  zsh: "Shell",
  console: "Shell",
  python: "Python",
  py: "Python",
  json: "JSON",
  yaml: "YAML",
  yml: "YAML",
  toml: "TOML",
  ts: "TypeScript",
  typescript: "TypeScript",
  js: "JavaScript",
  javascript: "JavaScript",
  sql: "SQL",
  dockerfile: "Dockerfile",
  html: "HTML",
  ini: "INI",
  http: "HTTP",
  text: "Text",
  plaintext: "Text",
  txt: "Text",
};

export function languageLabel(lang: string | undefined): string {
  if (!lang) return "Text";
  return LANGUAGE_LABELS[lang.toLowerCase()] ?? lang.toUpperCase();
}

/** Toolbar markup placed above a <pre>: language label and copy button. */
export function codeToolbar(lang: string | undefined): string {
  return (
    '<div class="code-head">' +
    `<span class="code-lang">${languageLabel(lang)}</span>` +
    '<button type="button" class="copy-button" data-copy>' +
    '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false"><rect x="5" y="5" width="9" height="9" rx="1.5"/><path d="M11 5V3.5A1.5 1.5 0 0 0 9.5 2h-6A1.5 1.5 0 0 0 2 3.5v6A1.5 1.5 0 0 0 3.5 11H5"/></svg>' +
    '<span data-copy-label>Copy</span></button>' +
    "</div>"
  );
}

/** Wrap every highlighted <pre> in rendered HTML with the code-block chrome. */
export function enhanceCodeBlocks(html: string): string {
  return html.replace(/<pre\b([^>]*)>([\s\S]*?)<\/pre>/g, (_m, attrs: string, body: string) => {
    const lang = attrs.match(/data-language="([^"]*)"/)?.[1];
    const focusable = /tabindex=/.test(attrs) ? attrs : `${attrs} tabindex="0"`;
    return `<div class="code-block">${codeToolbar(lang)}<pre${focusable}>${body}</pre></div>`;
  });
}

const CALLOUTS: Record<string, string> = {
  NOTE: "Note",
  TIP: "Tip",
  IMPORTANT: "Important",
  WARNING: "Warning",
  CAUTION: "Caution",
};

/** Turn GitHub-style alerts (> [!NOTE]) into callouts. */
export function enhanceCallouts(html: string): string {
  return html.replace(
    /<blockquote>\s*<p>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(?:<br\s*\/?>)?\s*([\s\S]*?)<\/blockquote>/g,
    (_m, kind: string, rest: string) => {
      const type = kind === "WARNING" || kind === "CAUTION" ? "warning" : kind === "TIP" ? "tip" : "note";
      return `<aside class="callout callout--${type}" role="note"><p class="callout-title">${CALLOUTS[kind]}</p><p>${rest}</aside>`;
    },
  );
}
