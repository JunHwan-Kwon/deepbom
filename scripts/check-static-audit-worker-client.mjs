import assert from "node:assert/strict";

import { createStaticAuditWorkerClient } from "../web/lib/static-audit-worker-client.js";

// Worker URLs follow the module, never a document base.
const { browserAssetUrl } = await import("../web/lib/browser-asset-url.js");
const origin="https://example.org",workerPath="workers/static-audit-worker.js";
for(const path of ["/","/medical","/sub/web/"]){
  globalThis.document={baseURI:origin+path};
  assert.equal(browserAssetUrl("./"+workerPath,"../"+workerPath,origin+"/sub/web/lib/client.js").href,origin+"/sub/web/"+workerPath);
}
delete globalThis.document;

class FakeWorker {
  constructor(mode) {
    this.mode = mode;
    this.listeners = new Map();
    this.messages = [];
    this.terminated = false;
  }

  addEventListener(type, listener) { this.listeners.set(type, listener); }

  postMessage(message) {
    this.messages.push(message);
    if (this.mode === "throw") throw new Error("postMessage failed");
    if (this.mode === "hang") return;
    if (message.operation === "load_model") this.filename = message.payload.filename;
    const emit = (data, delay) => setTimeout(() => {
      if (!this.terminated) this.listeners.get("message")?.({ data });
    }, delay);
    const loading = message.operation === "load_model";
    emit({ id: message.id, type: "status", phase: loading ? "loaded" : "analyzing" }, 2);
    emit({ id: message.id, type: "result", result: loading ? {loaded:true} : this.mode === "identity" ? this.filename : {status:"ok"} }, 7);
  }

  terminate() { this.terminated = true; }
}

const workers = [];
const client = createStaticAuditWorkerClient({ inactivityTimeoutMs:25, createWorker:()=>{
  const worker=new FakeWorker(workers.length ? "success" : "hang");
  workers.push(worker);return worker;
}});
const a={bytes:new Uint8Array([1]),filename:"A"},b={bytes:new Uint8Array([2]),filename:"B"};
await assert.rejects(client.run("analyze",a),/timed out.*load_model/i);
assert(workers[0].terminated);
const statuses=[];
assert.deepEqual(await client.run("analyze",{...a,onStatus:s=>statuses.push(s)}),{status:"ok"});
assert.deepEqual(statuses,["loaded","analyzing"]);assert.equal(workers.length,2);
client.reset();assert(workers[1].terminated);
const file=(name,path=name)=>({name,size:16,slice(){},webkitRelativePath:path});
assert.deepEqual(await client.runFile("metadata_analyze",{file:file("fixture.gguf"),format:"gguf"}),{status:"ok"});
assert.equal(workers.length,3);
const files=["model.mlmodel","weights/weights.bin"].map(path=>file(path.split("/").at(-1),"Fixture.mlpackage/Data/"+path));
await client.runFile("artifact_bundle_analyze",{files});
assert.deepEqual(workers[2].messages.at(-1).payload.files.map(f=>f.path),files.map(f=>f.webkitRelativePath));
assert.throws(()=>client.runFile("metadata_analyze",{}),/exactly one file or one non-empty file array/);
await assert.rejects(client.run("analyze",{...a,bytes:new ArrayBuffer(1)}),/Uint8Array bytes/);
client.reset();
assert.throws(()=>createStaticAuditWorkerClient({inactivityTimeoutMs:0}),/positive safe integer/);

// Model loading and use remain atomic, including reset.
const identityWorker = new FakeWorker("identity");
const identity = createStaticAuditWorkerClient({ createWorker: () => identityWorker });
assert.deepEqual(await Promise.all([a,a,b,a].map(input => identity.run("analyze", input))), ["A","A","B","A"]);
assert.equal(identityWorker.messages.filter(m => m.operation === "load_model").length, 3);
const abandoned = Promise.allSettled([identity.run("analyze", a), identity.run("analyze", b)]);
identity.reset();
assert((await abandoned).every(r => r.status === "rejected"));
assert.equal(identityWorker.messages.length, 7);
for (const failure of ["constructor", "throw"]) {
  const created = [];
  let attempt = 0;
  const retry = createStaticAuditWorkerClient({ inactivityTimeoutMs: 35, createWorker: () => {
    const mode = attempt++ === 0 ? failure : "identity";
    if (mode === "constructor") throw new Error("construction failed");
    const w = new FakeWorker(mode); created.push(w); return w;
  }});
  await assert.rejects(retry.run("analyze", a), /failed/);
  assert.equal(await retry.run("analyze", b), "B");
  await new Promise(r => setTimeout(r, 60));
  assert.equal(created.at(-1).terminated, false, "No stale timeout");
  const old = created.at(-1); retry.reset();
  const pending = retry.run("analyze", a);
  await new Promise(r => setTimeout(r, 1));
  for (const type of ["error", "messageerror"]) old.listeners.get(type)({message:"late failure"});
  assert.equal(await pending, "A", "Stale worker");
  retry.reset();
}
console.log("Worker identity, cancellation, timeout, retry and stale events passed.");
