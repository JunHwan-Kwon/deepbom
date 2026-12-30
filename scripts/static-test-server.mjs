import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";

// A read that fails for any reason other than a missing path must not be
// reported as 404. Under load these servers hit transient descriptor and
// sharing errors, and answering "not found" turns them into module-fetch
// failures that look like product defects. Retry those once, then fail loudly.
const TRANSIENT_READ_CODES = new Set(["EMFILE", "ENFILE", "EBUSY", "EAGAIN", "EPERM", "EACCES"]);

export function createStaticTestServer(root, { directoryIndexes = false, responseHeaders = {} } = {}) {
  root = path.resolve(root);
  return createServer(async (request, response) => {
    let file;
    if (!["GET", "HEAD"].includes(request.method)) {
      response.setHeader("allow", "GET, HEAD");
      return send(response, 405, "text/plain", "method not allowed");
    }
    try {
      const url = new URL(request.url, "http://127.0.0.1");
      const pathname = decodeURIComponent(url.pathname);
      const relative = pathname === "/web/" ? "web/index.html"
        : pathname.replace(/^\/+/, "") + (directoryIndexes && pathname.endsWith("/") ? "index.html" : "");
      file = path.resolve(root, relative);
      if (!file.startsWith(`${root}${path.sep}`)) return send(response, 403, "text/plain", "forbidden");
    } catch {
      return send(response, 400, "text/plain", "bad request");
    }
    try {
      const body = await readContents(file);
      send(response, 200, mimeType(file), request.method === "HEAD" ? undefined : body, responseHeaders);
    } catch (error) {
      if (error?.code === "ENOENT" || error?.code === "EISDIR") {
        return send(response, 404, "text/plain", "not found");
      }
      console.error(`static-test-server: ${error?.code || "read failure"} for ${file}`);
      send(response, 500, "text/plain", "read failure");
    }
  });
}

async function readContents(file) {
  try {
    return await readFile(file);
  } catch (error) {
    if (!TRANSIENT_READ_CODES.has(error?.code)) throw error;
    await new Promise((resolve) => setTimeout(resolve, 25));
    return readFile(file);
  }
}

function send(response, status, type, body, extra = {}) {
  response.writeHead(status, { "content-type": type, "cache-control": "no-store", ...extra });
  response.end(body);
}

function mimeType(file) {
  return ({
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".xml": "application/xml; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".wasm": "application/wasm",
  })[path.extname(file).toLowerCase()] || "application/octet-stream";
}
