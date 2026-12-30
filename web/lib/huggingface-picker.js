import { discoverHuggingFace, hfFileUrl, hfLocator, hfCompanionPaths, hfSafePath, readBoundedResponse } from './huggingface-input.js';
import { sha256Hex } from './hash.js';
import { parseStrictJson } from './metadata-model-adapters.js';
import { createStaticAuditWorkerClient } from './static-audit-worker-client.js';
import { STATIC_AUDIT_OPERATION } from './static-audit-worker-protocol.js';

export const HF_BROWSER_LIMIT = 256 * 1024 * 1024;
export async function loadHuggingFaceSelection(catalog, selected, { fetchImpl = fetch, signal, onProgress, maximumBytes = HF_BROWSER_LIMIT, inspectOnnx } = {}) {
  const primary = catalog.models.find(row => row.path === selected);
  if (!primary) throw new Error('Choose a model file from the resolved repository.');
  const directory = selected.includes('/') ? selected.slice(0, selected.lastIndexOf('/') + 1) : '';
  let remaining = maximumBytes; const members = []; const files = new Map();
  async function acquire(name) {
    hfSafePath(name);
    if (files.has(name)) return files.get(name);
    if (files.size >= 1024) throw new Error('This package has too many files for browser download. Use the CLI.');
    const row = catalog.files.find(value => value.path === name);
    if (!row) throw new Error(`Required companion is missing: ${name}`);
    if (row.size !== null && row.size > remaining) throw new Error('This model exceeds the 256 MiB browser download limit. Use the CLI command below or select a downloaded package.');
    const response = await fetchImpl(hfFileUrl(catalog.repository, catalog.revision, name), { signal, credentials: 'omit', redirect: 'follow' });
    const bytes = await readBoundedResponse(response, remaining, { signal, total: row.size, onProgress: event => onProgress?.({ ...event, path: name }) });
    if (row.size !== null && bytes.length !== row.size) throw new Error(`Downloaded size differs from the selected revision: ${name}`);
    const digest = await sha256Hex(bytes);
    if (row.sha256 && digest !== row.sha256) throw new Error(`Downloaded SHA-256 differs from Hugging Face metadata: ${name}`);
    remaining -= bytes.length;
    const file = new File([bytes], name.split('/').pop(), { type: 'application/octet-stream' });
    Object.defineProperty(file, 'webkitRelativePath', { value: 'hf-model/' + (name.startsWith(directory) ? name.slice(directory.length) : name) });
    files.set(name, file); members.push({ path: name, sha256: digest, byte_length: bytes.length });
    return file;
  }
  const file = await acquire(selected); let kind = 'file'; let sidecars = [];
  if (/\.safetensors(?:\.index\.json)?$/i.test(selected)) {
    if (/\.index\.json$/i.test(selected)) {
      if (file.size > 16 * 1024 * 1024) throw new Error('SafeTensors index exceeds the 16 MiB limit.');
      const index = parseStrictJson(await file.text(), 'Hugging Face shard index');
      if (!index?.weight_map || typeof index.weight_map !== 'object' || Array.isArray(index.weight_map)) throw new Error('SafeTensors index has no valid weight_map.');
      const paths = [...new Set(Object.values(index.weight_map))];
      if (!paths.length || paths.length > 1024) throw new Error('SafeTensors shard count exceeds the browser limit. Use the CLI.');
      for (const name of paths) {
        if (!/\.safetensors$/i.test(hfSafePath(name))) throw new Error('SafeTensors index has an invalid shard path.');
        await acquire(directory + name);
      }
    }
    for (const name of hfCompanionPaths(catalog, selected)) await acquire(name);
    kind = 'bundle';
  } else if (/\.onnx$/i.test(selected) && inspectOnnx) {
    const paths = [...new Set(await inspectOnnx(file, signal))];
    for (const name of paths) sidecars.push(await acquire(directory + hfSafePath(name)));
  }
  return { kind, file, files: [...files.values()], sidecars, receipt: {
    schema: 'deepbom.huggingface_browser_acquisition.v1', repository: catalog.repository,
    revision: catalog.revision, primary: selected, canonical_locator: hfLocator(catalog.repository, catalog.revision, selected),
    files: members, model_execution: false, source_authenticity_verified: false,
  } };
}

export async function inspectHuggingFaceOnnx(file, signal, createClient = createStaticAuditWorkerClient) {
  const client = createClient(), cancel = () => client.reset();
  signal?.addEventListener('abort', cancel, { once: true });
  try {
    signal?.throwIfAborted();
    const bytes = new Uint8Array(await file.arrayBuffer());
    signal?.throwIfAborted();
    const analysis = await client.run(STATIC_AUDIT_OPERATION.ONNX_ANALYZE, { bytes, filename: file.name });
    signal?.throwIfAborted();
    return (analysis.onnx_external_data?.tensors || []).map(row => row.normalized_location).filter(Boolean);
  } finally {
    signal?.removeEventListener('abort', cancel);
    client.reset();
  }
}

export function installHuggingFacePicker({ root, onArtifact, inspectOnnx = inspectHuggingFaceOnnx, fetchImpl = fetch }) {
  if (!root) return;
  root.dataset.ready = 'true';
  const input = root.querySelector('[data-hf-input]'), lookup = root.querySelector('[data-hf-lookup]');
  const choices = root.querySelector('[data-hf-choices]'), select = root.querySelector('[data-hf-select]');
  const load = root.querySelector('[data-hf-load]'), cancel = root.querySelector('[data-hf-cancel]');
  const status = root.querySelector('[data-hf-status]'), command = root.querySelector('[data-hf-command]');
  const copy = root.querySelector('[data-hf-copy]'), receiptButton = root.querySelector('[data-hf-receipt]');
  let catalog = null, controller = null, generation = 0, receipt = null;
  function selectedCommand() {
    if (!catalog || !select.value) return '';
    const locator = hfLocator(catalog.repository, catalog.revision, select.value);
    return `deepbom audit '${locator.replaceAll("'", "'\\''")}' --summary`;
  }
  function updateChoice() {
    command.textContent = selectedCommand();
    const row = catalog?.models.find(model => model.path === select.value);
    load.disabled = !row || (row.size !== null && row.size > HF_BROWSER_LIMIT);
    if (row && load.disabled) command.closest('details').open = true;
    if (row && load.disabled) status.textContent = 'This file is larger than 256 MiB. Use the CLI command or download it and select the local file.';
    else if (row) status.textContent = 'Ready. The selected version and any required companion files will be used.';
  }
  function busy(value) { lookup.disabled = value; input.disabled = value; select.disabled = value; load.disabled = value || !catalog; cancel.hidden = !value; }
  async function execute(task) {
    controller?.abort(); const current = ++generation; controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(new Error('Download timed out. Use the local CLI or retry.')), 5 * 60 * 1000);
    busy(true);
    try { await task(controller.signal); }
    catch (error) { if (current === generation) status.textContent = controller.signal.aborted ? 'Cancelled. You can choose another model or retry.' : String(error?.message || error); }
    finally { clearTimeout(timeout); if (current === generation) { busy(false); if (catalog) { const row = catalog.models.find(model => model.path === select.value); load.disabled = !row || (row.size !== null && row.size > HF_BROWSER_LIMIT); } } }
  }
  lookup.addEventListener('click', () => execute(async signal => {
    catalog = null; choices.hidden = true; receipt = null; receiptButton.hidden = true;
    status.textContent = 'Looking up model files…';
    catalog = await discoverHuggingFace(input.value, { fetchImpl, signal });
    select.replaceChildren();
    for (const row of catalog.models) {
      const option = document.createElement('option'); option.value = row.path;
      option.textContent = `${row.path} — ${row.size === null ? 'size unavailable' : row.size < 1048576 ? (row.size / 1024).toFixed(1) + ' KiB' : (row.size / 1048576).toFixed(1) + ' MiB'}`;
      select.append(option);
    }
    select.value = catalog.selected || catalog.models[0].path; choices.hidden = false; updateChoice();
  }));
  input.addEventListener('keydown', event => { if (event.key === 'Enter' && !lookup.disabled) { event.preventDefault(); lookup.click(); } });
  select.addEventListener('change', updateChoice);
  load.addEventListener('click', () => execute(async signal => {
    receipt = null; receiptButton.hidden = true;
    const loaded = await loadHuggingFaceSelection(catalog, select.value, { signal, fetchImpl, inspectOnnx,
      onProgress: event => { status.textContent = `Downloading ${event.path}: ${(event.loaded / 1048576).toFixed(1)} MiB${event.total !== null ? ' / ' + (event.total / 1048576).toFixed(1) + ' MiB' : ''}`; },
    });
    signal.throwIfAborted();
    await onArtifact(loaded); receipt = loaded.receipt; receiptButton.hidden = false;
    status.textContent = `Loaded ${loaded.files.length} file(s). Analysis started. Download the source receipt to retain file hashes and the selected version.`;
  }));
  cancel.addEventListener('click', () => controller?.abort());
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(selectedCommand()); status.textContent = 'CLI command copied.'; }
    catch { status.textContent = 'Select and copy the CLI command below.'; }
  });
  receiptButton.addEventListener('click', () => {
    if (!receipt) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(receipt, null, 2) + '\n'], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = url; link.download = 'huggingface-source-receipt.json'; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  });
  const deepLink=typeof location!=='undefined'?new URLSearchParams(location.search).get('hf'):null;
  if(deepLink){input.value=deepLink;root.open=true;lookup.click();}
  return { cancel: () => controller?.abort() };
}
