import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

import { registerServiceWorker } from "../web/lib/service-worker.js";

const workerSource = await readFile("web/sw.js", "utf8");
const currentCacheName = /const CACHE_NAME = "([^"]+)";/.exec(workerSource)?.[1];
assert(currentCacheName, "Service worker must declare CACHE_NAME.");
const currentCacheVersion = Number(/-v(\d+)$/.exec(currentCacheName)?.[1]);
assert(Number.isSafeInteger(currentCacheVersion), "Service-worker cache version must be numeric.");

await existingControllerReplacementReloadsOnce();
await initialControllerClaimDoesNotReload();
await priorAppCacheMigrationNavigatesExistingWindows();
await currentCacheActivationDoesNotNavigateWindows();
assert.deepEqual((await runWorkerActivation([currentCacheName,"unrelated-app-cache"])).deleted,[]);
await cachedRedirectNavigation();

console.log("Service-worker lifecycle check passed (atomic controller replacement and first-install stability).");

async function existingControllerReplacementReloadsOnce() {
  const oldController = { id: "old" };
  const nextController = { id: "next" };
  const harness = createHarness(oldController);
  registerServiceWorker(harness.options);
  await settle();

  assert.equal(harness.registerCalls, 1);
  assert.equal(harness.updateCalls, 1);
  assert.deepEqual(harness.registerOptions, { scope: "/", updateViaCache: "none" });
  harness.setController(nextController);
  harness.dispatchServiceWorker("controllerchange");
  harness.dispatchServiceWorker("controllerchange");
  assert.equal(harness.reloadCalls, 1, "A replacement controller must reload exactly once.");
  assert.equal(harness.infoCalls, 1);
}

async function initialControllerClaimDoesNotReload() {
  const harness = createHarness(null);
  registerServiceWorker(harness.options);
  await settle();

  harness.setController({ id: "first" });
  harness.dispatchServiceWorker("controllerchange");
  assert.equal(harness.reloadCalls, 0, "The first controller claim must not reload a fresh page.");
}

async function priorAppCacheMigrationNavigatesExistingWindows() {
  const result = await runWorkerActivation([
    "tflite-wasm-static-audit-v438-old-build",
    `tflite-wasm-static-audit-v${currentCacheVersion - 1}-previous-build`,
    currentCacheName,
  ]);
  assert.deepEqual(result.deleted, [
    "tflite-wasm-static-audit-v438-old-build",
    `tflite-wasm-static-audit-v${currentCacheVersion - 1}-previous-build`,
  ]);
  assert.equal(result.claims, 1);
  assert.equal(result.matchAllCalls, 1);
  assert.deepEqual(result.navigated, ["https://deepbom.org/web/"]);
}

async function currentCacheActivationDoesNotNavigateWindows() {
  const result = await runWorkerActivation([currentCacheName]);
  assert.deepEqual(result.deleted, []);
  assert.equal(result.claims, 1);
  assert.equal(result.matchAllCalls, 0);
  assert.deepEqual(result.navigated, []);
}

async function runWorkerActivation(cacheKeys) {
  const listeners = new Map();
  const deleted = [];
  const navigated = [];
  let claims = 0;
  let matchAllCalls = 0;
  const context = {
    URL,
    Promise,
    console,
    caches: {
      async keys() { return [...cacheKeys]; },
      async delete(key) { deleted.push(key); return true; },
      async open() { throw new Error("install cache should not run in activation test"); },
      async match() { return null; },
    },
    self: {
      addEventListener(type, listener) { listeners.set(type, listener); },
      skipWaiting() {},
      clients: {
        async claim() { claims += 1; },
        async matchAll(options) {
          matchAllCalls += 1;
          assert.equal(options.type, "window");
          assert.equal(options.includeUncontrolled, true);
          return [{
            url: "https://deepbom.org/web/",
            async navigate(url) { navigated.push(url); },
          }];
        },
      },
    },
  };
  vm.runInNewContext(workerSource, context, { filename: "web/sw.js" });
  const activate = listeners.get("activate");
  assert(activate, "Service worker must install an activate handler.");
  let completion;
  activate({ waitUntil(promise) { completion = promise; } });
  await completion;
  return { deleted, navigated, claims, matchAllCalls };
}

function createHarness(initialController) {
  const windowListeners = new Map();
  const serviceWorkerListeners = new Map();
  const state = {
    registerCalls: 0,
    registerOptions: null,
    updateCalls: 0,
    reloadCalls: 0,
    infoCalls: 0,
  };
  const serviceWorker = {
    controller: initialController,
    addEventListener(type, listener) {
      serviceWorkerListeners.set(type, listener);
    },
    async register(url, options) {
      state.registerCalls += 1;
      assert.equal(url, new URL("../web/sw.js", import.meta.url).href);
      state.registerOptions = options;
      return {
        async update() {
          state.updateCalls += 1;
        },
      };
    },
  };
  const harness = {
    options: {
      windowRef: {
        addEventListener(type, listener) {
          windowListeners.set(type, listener);
        },
        location: {
          reload() {
            state.reloadCalls += 1;
          },
        },
      },
      navigatorRef: { serviceWorker },
      log: {
        info() {
          state.infoCalls += 1;
        },
        warn() {},
      },
    },
    dispatchWindow(type) {
      windowListeners.get(type)?.();
    },
    dispatchServiceWorker(type) {
      serviceWorkerListeners.get(type)?.();
    },
    setController(controller) {
      serviceWorker.controller = controller;
    },
  };
  Object.defineProperties(harness, {
    registerCalls: { get: () => state.registerCalls },
    registerOptions: { get: () => state.registerOptions },
    updateCalls: { get: () => state.updateCalls },
    reloadCalls: { get: () => state.reloadCalls },
    infoCalls: { get: () => state.infoCalls },
  });
  return harness;
}

async function settle() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

async function cachedRedirectNavigation() {
  for (const offline of [false, true]) {
    let handler, networkCalls = 0;
    const cached = new Response("cached shell", { headers: { "content-type": "text/html" } });
    Object.defineProperty(cached, "redirected", { value: true });
    const redirect = Response.redirect("https://deepbom.org/", 308);
    const context = {
      URL, Response, console,
      self: { location: { origin: "https://deepbom.org" }, addEventListener(type, fn) { if (type === "fetch") handler = fn; } },
      caches: { async open() { return { async match() { return cached; } }; } },
      async fetch() { networkCalls++; if (offline) throw new TypeError("offline"); return redirect; },
    };
    vm.runInNewContext(workerSource, context);
    let completion;
    handler({ request: { url: "https://deepbom.org/web/", method: "GET", mode: "navigate" }, respondWith(p) { completion = p; } });
    const response = await completion;
    assert.equal(networkCalls, 1, "A followed cached redirect must not satisfy a manual navigation.");
    if (offline) {
      assert.equal(response.redirected, false);
      assert.equal(response.headers.get("content-type"), "text/html");
      assert.equal(await response.text(), "cached shell");
    } else {
      assert.equal(response, redirect, "Let the browser follow the current canonical redirect.");
    }
  }
}
