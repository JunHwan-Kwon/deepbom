import assert from "node:assert/strict";
import { runInNewContext } from "node:vm";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { normalizePath } from "./path-utils.mjs";
import { readSwRuntimeCacheableSuffixes } from "./sw-utils.mjs";

const htmlPath = "web/index.html";
const html = readFileSync(htmlPath, "utf8");
const runtimeSuffixes = new Set(readSwRuntimeCacheableSuffixes());
const errors = [];

const importMaps = [...html.matchAll(/<script\s+type="importmap"\s*>([\s\S]*?)<\/script>/g)].map((match) => match[1]);
if (!importMaps.length) {
  errors.push(`${htmlPath} must define an importmap for browser runtime dependencies.`);
}

let checkedImports = 0;
for (const source of importMaps) {
  const parsed = parseImportMap(source);
  for (const [name, specifier] of Object.entries(parsed.imports || {})) {
    if (!specifier.startsWith("../node_modules/")) {
      continue;
    }
    checkedImports += 1;
    const repoPath = normalizePath(path.join(path.dirname(htmlPath), specifier));
    const suffix = `/${repoPath}`;
    if (!existsSync(repoPath)) {
      errors.push(`importmap entry ${name} points to missing file ${repoPath}.`);
    }
    if (!runtimeSuffixes.has(suffix)) {
      errors.push(`importmap entry ${name} (${specifier}) is not listed in RUNTIME_CACHEABLE_SUFFIXES as ${suffix}.`);
    }
  }
}

if (!checkedImports) {
  errors.push(`${htmlPath} importmap did not include any ../node_modules runtime imports.`);
}

if (errors.length) {
  console.error("Import map runtime cache check failed:");
  for (const error of errors) {
    console.error(`- ${error}`);
  }
  process.exit(1);
}

console.log(`Import map runtime cache check passed (${checkedImports} runtime imports).`);

function parseImportMap(source) {
  try {
    return JSON.parse(source);
  } catch (error) {
    errors.push(`Invalid importmap JSON: ${error.message}`);
    return {};
  }
}

// An old worker may recreate its deleted cache after an in-flight response.
// The active worker must read only its own version, even when that stale cache
// is first in CacheStorage's insertion order.
const listeners = new Map(), stores = new Map();
const key = request => typeof request === "string" ? request : request.url;
const caches = {
  async open(name) {
    if (!stores.has(name)) stores.set(name, new Map());
    const entries = stores.get(name);
    return {
      async match(request) { return entries.get(key(request))?.clone(); },
      async put(request, response) { entries.set(key(request), response.clone()); },
    };
  },
  async keys() { return [...stores.keys()]; },
  async delete(name) { return stores.delete(name); },
  async match(request) {
    for (const entries of stores.values()) if (entries.has(key(request))) return entries.get(key(request)).clone();
  },
};
const request = new Request("https://deepbom.org/web/lib/build-metadata.js");
const stale = await caches.open("tflite-wasm-static-audit-v1");
await stale.put(request, new Response("old-build"));
let networkReads = 0, reloads = 0;
runInNewContext(readFileSync("web/sw.js", "utf8"), {
  self: {
    location: new URL("https://deepbom.org/web/sw.js"), addEventListener: (name, handler) => listeners.set(name, handler),
    clients: {claim: async () => {}, matchAll: async () => [{url: "https://deepbom.org/web/", navigate: () => { reloads++; return new Promise(() => {}); }}]},
  },
  caches, URL, fetch: async () => { networkReads++; return new Response("current-build"); },
});
async function fetchAsset() {
  let response;
  const writes = [];
  listeners.get("fetch")({request, respondWith: value => { response = value; }, waitUntil: value => writes.push(value)});
  const text = await (await response).text();
  await Promise.all(writes);
  return text;
}
assert.equal(await fetchAsset(), "current-build", "An outgoing worker's cache must not satisfy a current-version miss");
await stale.put(request, new Response("late-old-build"));
assert.equal(await fetchAsset(), "current-build", "A late old-version write must not replace the active cache");
assert.equal(networkReads, 1, "The current version must still support cache hits");
console.log("Service worker version isolation passed (stale cache, late write, current hit).");

let activation;
listeners.get("activate")({waitUntil: value => { activation = value; }});
let timer;
try {
  await Promise.race([activation, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error("Activation waited for its own navigation")), 1000); })]);
} finally { clearTimeout(timer); }
assert.equal(reloads, 1, "Replacing an app cache must start an atomic page reload");
assert(!(await caches.keys()).includes("tflite-wasm-static-audit-v1"));
console.log("Service worker activation passed (reload starts without blocking activation).");
