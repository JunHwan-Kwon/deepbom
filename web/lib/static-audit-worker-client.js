import { STATIC_AUDIT_OPERATION } from "./static-audit-worker-protocol.js";
import { browserAssetUrl } from "./browser-asset-url.js";

const WORKER_URL = browserAssetUrl("./workers/static-audit-worker.js", "../workers/static-audit-worker.js", import.meta.url);

export function createStaticAuditWorkerClient({ createWorker = null, inactivityTimeoutMs = 300_000 } = {}) {
  if (!Number.isSafeInteger(inactivityTimeoutMs) || inactivityTimeoutMs <= 0) {
    throw new Error("Static audit Worker inactivity timeout must be a positive safe integer.");
  }
  let worker = null, sequence = 0, generation = 0, loaded = {};
  let modelQueue = Promise.resolve();
  const pending = new Map();

  function ensureWorker() {
    if (worker) return worker;
    worker = createWorker ? createWorker() : new Worker(WORKER_URL, { type: "module", name: "deepbom-static-audit" });
    worker.addEventListener("message", handleMessage);
    const active = worker;
    const fail = message => { if (worker === active) failWorker(message); };
    worker.addEventListener("error", event => fail(event.message || "Static audit worker failed."));
    worker.addEventListener("messageerror", () => fail("Static audit worker returned an unreadable message."));
    return worker;
  }

  function handleMessage({ data }) {
    const request = pending.get(data?.id);
    if (!request) return;
    if (data.type === "status") {
      armTimeout(data.id, request);
      request.onStatus?.(data.phase || "Analyzing artifact", data.progress || null);
      return;
    }
    pending.delete(data.id);
    clearTimeout(request.timeoutId);
    if (data.type === "result") request.resolve(data.result);
    else request.reject(new Error(data.error?.message || "Static audit worker failed."));
  }

  function failWorker(message) {
    generation++;
    modelQueue = Promise.resolve();
    for (const request of pending.values()) {
      clearTimeout(request.timeoutId);
      request.reject(new Error(message));
    }
    pending.clear();
    worker?.terminate();
    worker = null;
    loaded = {};
  }

  function request(operation, payload = {}, onStatus = null) {
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      const state = { resolve, reject, onStatus, operation, timeoutId: null };
      pending.set(id, state);
      armTimeout(id, state);
      try { ensureWorker().postMessage({ id, operation, payload }); }
      catch (error) { failWorker(error.message); }
    });
  }

  function armTimeout(id, state) {
    clearTimeout(state.timeoutId);
    state.timeoutId = setTimeout(() => {
      if (!pending.has(id)) return;
      failWorker(`Static audit worker timed out after ${inactivityTimeoutMs} ms without progress during ${state.operation}.`);
    }, inactivityTimeoutMs);
  }

  async function run(operation, { bytes, filename, onStatus = null, ...payload }) {
    if (!(bytes instanceof Uint8Array)) {
      throw new Error("Static audit Worker model operations require Uint8Array bytes.");
    }
    const epoch = generation;
    const check = () => { if (epoch !== generation) throw new Error("Static audit worker was reset."); };
    // Loading and using a model form one unit; resets also invalidate queued work.
    const next = modelQueue.then(async () => {
      check();
      if (bytes !== loaded.bytes || filename !== loaded.filename) {
        await request(STATIC_AUDIT_OPERATION.LOAD_MODEL, { bytes, filename }, onStatus);
        check();
        loaded = { bytes, filename };
      }
      return request(operation, payload, onStatus);
    });
    modelQueue = next.catch(() => {});
    return next;
  }

  function runFile(operation, { file = null, files = null, onStatus = null, ...payload }) {
    const valid = f => Boolean(f && typeof f.slice === "function" && Number.isFinite(f.size));
    const hasFile = valid(file), hasFiles = Array.isArray(files) && files.length > 0 && files.every(valid);
    if (hasFile === hasFiles) {
      throw new Error("Static audit Worker file operations require exactly one file or one non-empty file array.");
    }
    const input = hasFile ? { file } : {
      files: files.map(file => ({ file, path: String(file.webkitRelativePath || file.name || "") })),
    };
    return request(operation, { ...payload, ...input }, onStatus);
  }

  return { reset: () => failWorker("Static audit worker was reset."), run, runFile };
}
