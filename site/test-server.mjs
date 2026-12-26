// Static server for the built site, mirroring GitHub Pages: files are served
// under /methodos/ and unknown paths return dist/404.html with status 404.
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";

const port = Number(process.env.PORT ?? 4325);
const root = resolve("dist");
const contentTypes = {
  ".css": "text/css; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
  ".wasm": "application/wasm",
};

function isFile(path) {
  return existsSync(path) && statSync(path).isFile();
}

const server = createServer((request, response) => {
  const requestPath = decodeURIComponent(new URL(request.url ?? "/", "http://localhost").pathname);
  const relativePath = requestPath.startsWith("/methodos/")
    ? requestPath.slice("/methodos/".length)
    : requestPath.replace(/^\/+/, "");
  let candidate = normalize(join(root, relativePath || "index.html"));
  if (existsSync(candidate) && statSync(candidate).isDirectory()) {
    candidate = join(candidate, "index.html");
  }
  const insideRoot = candidate === root || candidate.startsWith(`${root}/`);
  if (!insideRoot || !isFile(candidate)) {
    const notFound = join(root, "404.html");
    if (isFile(notFound)) {
      response.writeHead(404, { "content-type": contentTypes[".html"] });
      createReadStream(notFound).pipe(response);
    } else {
      response.writeHead(404).end("Not found");
    }
    return;
  }
  response.writeHead(200, { "content-type": contentTypes[extname(candidate)] ?? "application/octet-stream" });
  createReadStream(candidate).pipe(response);
});

server.listen(port, "127.0.0.1", () => console.log(`listening on http://127.0.0.1:${port}/methodos/`));
