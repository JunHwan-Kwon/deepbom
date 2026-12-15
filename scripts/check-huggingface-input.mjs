import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { discoverHuggingFace, parseHuggingFaceInput, readBoundedResponse } from '../web/lib/huggingface-input.js';
import { loadHuggingFaceSelection, inspectHuggingFaceOnnx } from '../web/lib/huggingface-picker.js';
import { resolveArtifactSource } from '../bin/remote-artifact-resolver.mjs';
import { resolveHuggingFaceSafeTensorsClosure } from '../bin/remote-artifact-closure.mjs';
import { loadCliBundleMembers } from '../bin/deepbom-input.mjs';
import { readArtifactBundle } from '../web/lib/artifact-bundle.js';
const revision = 'b'.repeat(40), repository = 'owner/model';
const header = Buffer.from(JSON.stringify({ 'weight': { dtype: 'F32', shape: [1], data_offsets: [0, 4] } }));
const prefix = Buffer.alloc(8); prefix.writeBigUInt64LE(BigInt(header.length));
const tensor = Buffer.concat([prefix, header, Buffer.from([0, 0, 128, 63])]);
const payloads = new Map([
  ['weights/model.safetensors', tensor],
  ['weights/config.json', Buffer.from(JSON.stringify({ model_type: 'llama', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 1 }))],
  ['weights/model.safetensors.index.json', Buffer.from(JSON.stringify({ weight_map: { weight: 'model.safetensors' } }))],
]);
const digest = data => createHash('sha256').update(data).digest('hex');
const metadata = { id: repository, sha: revision, siblings: [...payloads].map(([rfilename, bytes]) => ({ rfilename, size: bytes.length, lfs: { sha256: digest(bytes) } })) };
let requests = [];
const fetchImpl = async (url, options = {}) => {
  requests.push({ url: String(url), options });
  if (String(url).includes('/api/models/')) return Response.json(metadata);
  const match = String(url).match(new RegExp(`/resolve/${revision}/(.+)$`));
  assert.ok(match, 'file requests are pinned to the metadata commit');
  const bytes = payloads.get(decodeURIComponent(match[1]));
  return bytes ? new Response(bytes, { headers: { 'content-length': String(bytes.length) } }) : new Response('', { status: 404 });
};
assert.deepEqual(parseHuggingFaceInput('owner/model'), { repository, revision: 'main', file: null });
assert.equal(parseHuggingFaceInput('https://huggingface.co/owner/model/blob/main/weights/model.safetensors?download=true').file, 'weights/model.safetensors');
assert.equal(parseHuggingFaceInput('https://huggingface.co/owner/model/tree/release%2Fv1').revision, 'release/v1');
for (const value of ['https://evil.test/owner/model', 'https://user:pass@huggingface.co/owner/model', 'https://huggingface.co/datasets/owner/model', 'https://huggingface.co/owner/model/blob/main/%2e%2e%2fescape', 'owner/model/extra']) assert.throws(() => parseHuggingFaceInput(value));
const catalog = await discoverHuggingFace('https://huggingface.co/owner/model', { fetchImpl });
assert.equal(catalog.models.length, 2); assert.equal(catalog.revision, revision);
const loaded = await loadHuggingFaceSelection(catalog, 'weights/model.safetensors', { fetchImpl });
assert.equal(loaded.kind, 'bundle'); assert.equal(loaded.files.length, 2);
assert.equal(loaded.files.find(file => file.name === 'config.json').webkitRelativePath, 'hf-model/config.json');
assert.equal(loaded.receipt.files[0].sha256, digest(tensor));
const shards = await loadHuggingFaceSelection(catalog, 'weights/model.safetensors.index.json', { fetchImpl });
assert.equal(shards.files.length, 3);
await assert.rejects(loadHuggingFaceSelection(catalog, 'weights/model.safetensors', { fetchImpl, maximumBytes: 10 }), /limit/);
await assert.rejects(loadHuggingFaceSelection(catalog, 'weights/model.safetensors', { fetchImpl: async () => new Response(Buffer.alloc(tensor.length)) }), /SHA-256/);
await assert.rejects(discoverHuggingFace('owner/model', { fetchImpl: async () => Response.json({ ...metadata, sha: 'main' }) }), /inconsistent/);
await assert.rejects(discoverHuggingFace('owner/model', { fetchImpl: async () => Response.json({ ...metadata, siblings: [...metadata.siblings, metadata.siblings[0]] }) }), /duplicate/);
for(const status of [401,403])await assert.rejects(discoverHuggingFace('owner/model', { fetchImpl: async () => new Response('', { status }) }), /not found, or access is required/);
await assert.rejects(discoverHuggingFace('owner/model', { fetchImpl: async () => new Response('', { status:404 }) }), /not found.*model ID/);
await assert.rejects(discoverHuggingFace('owner/model', { fetchImpl: async () => new Response('', { status: 429 }) }), /rate limit/);
await assert.rejects(readBoundedResponse(new Response(new Uint8Array(20)), 10), /limit/);
const controller = new AbortController(); controller.abort();
await assert.rejects(readBoundedResponse(new Response(tensor), 1000, { signal: controller.signal }), /abort/i);
const onnxFile = new File([tensor], 'model.onnx');
let workerResets = 0;
const externalPaths = await inspectHuggingFaceOnnx(onnxFile, null, () => ({
  async run(operation, payload) {
    assert.equal(operation, 'onnx_analyze');
    assert.equal(payload.filename, 'model.onnx');
    assert.deepEqual(Buffer.from(payload.bytes), tensor);
    return { onnx_external_data: { tensors: [{ normalized_location: 'data/weights.bin' }] } };
  }, reset() { workerResets++; },
}));
assert.deepEqual(externalPaths, ['data/weights.bin']); assert.equal(workerResets, 1);
const workerAbort = new AbortController(); let rejectWorker;
let workerStarted; const started = new Promise(resolve => { workerStarted = resolve; });
const pendingInspection = inspectHuggingFaceOnnx(onnxFile, workerAbort.signal, () => ({
  run() { return new Promise((resolve, reject) => { rejectWorker = reject; workerStarted(); }); },
  reset() { rejectWorker?.(new Error('worker reset')); },
}));
const rejectedInspection = assert.rejects(pendingInspection, /worker reset/);
await started; workerAbort.abort(); await rejectedInspection;
const cache = await mkdtemp(path.join(tmpdir(), 'deepbom-hf-link-'));
try {
  requests = [];
  const url = 'https://huggingface.co/owner/model/blob/main/weights/model.safetensors';
  const primary = await resolveArtifactSource(url, { cacheDir: cache, fetchImpl, progress: null, environment: { HF_TOKEN: 'test-secret' } });
  assert.equal(primary.acquisition.source.immutability.value, revision);
  assert.equal(primary.acquisition.file.sha256, digest(tensor));
  assert.equal(JSON.stringify(primary).includes('test-secret'), false);
  assert.equal(requests[0].options.headers.Authorization, 'Bearer test-secret');
  const closed = await resolveHuggingFaceSafeTensorsClosure(url, primary, { cacheDir: cache, fetchImpl, progress: null });
  assert.equal(closed.closure.kind, 'huggingface_safetensors_repository');
  assert.equal(closed.virtual_bundle_members.length, 2);
  const bundle = await loadCliBundleMembers(closed.virtual_bundle_members);
  const parsed = await readArtifactBundle(bundle.files);
  assert.equal(parsed.analysis.artifact_bundle.kind, 'safetensors_single_file_repository');
  assert.ok(parsed.analysis.artifact_bundle.files.some(row => row.path.endsWith('/config.json')));
  await assert.rejects(resolveArtifactSource(url, { cacheDir: cache, fetchImpl, offline: true }), /pinned hf/);
  const pinned = await resolveArtifactSource(`https://huggingface.co/${repository}/resolve/${revision}/weights/model.safetensors`, { cacheDir: cache, fetchImpl, offline: true });
  assert.deepEqual(await readFile(pinned.path), tensor);
  const replay = await resolveArtifactSource(primary.acquisition.source.canonical_locator, { cacheDir: cache, fetchImpl: () => { throw new Error('offline fetch'); }, offline: true });
  assert.equal(replay.acquisition.file.sha256, digest(tensor));
  await assert.rejects(resolveArtifactSource('https://huggingface.co/owner/model', { cacheDir: cache, fetchImpl }), /Choose a model file/);
  await assert.rejects(resolveArtifactSource(url, { cacheDir: cache, fetchImpl, expectedSha256: '0'.repeat(64) }), /conflicts/);
} finally { await rm(cache, { recursive: true, force: true }); }
console.log('Hugging Face input: links, immutable resolution, single/sharded config preservation, browser digests, bounds, abortable ONNX worker, gated/rate-limit errors, offline replay and ambiguous selection passed.');
