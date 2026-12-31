// Resolve a user-facing Hub link once, then read only that immutable revision.
export const HF_CONFIG_FILES = Object.freeze([
  'config.json', 'tokenizer_config.json', 'generation_config.json', 'special_tokens_map.json',
  'chat_template.jinja', 'tokenizer.json', 'tokenizer.model', 'quant_config.json',
  'quantize_config.json', 'quantization_config.json',
]);
const COMMIT = /^[a-f0-9]{40}$/;
const MODEL = /\.(onnx|tflite|gguf|safetensors|mlmodel|pte|ptd|pb|h5|hdf5|keras|pt2|pt|pth|ckpt)$|\.safetensors\.index\.json$|(?:^|\/)pytorch_model(?:-\d+-of-\d+)?\.bin$/i;
export function hfSafePath(value) {
  if (typeof value !== 'string' || value.length > 2048 || !value || /[\\\x00-\x1f\x7f]/.test(value)
    || value.split('/').some(part => !part || part === '.' || part === '..') || /^[A-Za-z]:/.test(value)) {
    throw new Error('Hugging Face file path is invalid.');
  }
  return value;
}
export function parseHuggingFaceInput(value) {
  const raw = String(value || '').trim();
  const input = /^huggingface\.co\//i.test(raw) ? 'https://' + raw : raw;
  let repository, revision = 'main', file = null;
  if (/^https:\/\//i.test(input)) {
    const url = new URL(input);
    if (url.origin !== 'https://huggingface.co' || url.username || url.password) throw new Error('Use a huggingface.co model link.');
    const parts = url.pathname.replace(/^\/|\/$/g, '').split('/').map(decodeURIComponent);
    repository = parts.slice(0, 2).join('/');
    if (parts.length > 2) {
      if (!['blob', 'resolve', 'tree'].includes(parts[2]) || !parts[3]) throw new Error('Use a model repository or file link.');
      revision = parts[3];
      if (parts[2] !== 'tree') file = hfSafePath(parts.slice(4).join('/'));
      else if (parts.length > 4) throw new Error('Use the repository link or a specific model file link.');
    }
  } else {
    repository = input;
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(repository)
    || ['datasets', 'spaces', 'api', 'docs'].includes(repository.split('/')[0])) throw new Error('Enter a model ID such as owner/model, or its Hugging Face link.');
  if (!revision || revision.length > 200 || /[\x00-\x20\x7f?#\\]/.test(revision) || revision.split('/').some(p => !p || p === '.' || p === '..')) throw new Error('Hugging Face revision is invalid.');
  return { repository, revision, file };
}
export function hfLocator(repository, revision, file) {
  if (!COMMIT.test(revision)) throw new Error('A resolved 40-character commit is required.');
  return `hf://${repository}@${revision}/${hfSafePath(file)}`;
}
export function hfFileUrl(repository, revision, file) {
  hfLocator(repository, revision, file);
  return `https://huggingface.co/${repository}/resolve/${revision}/${hfSafePath(file).split('/').map(encodeURIComponent).join('/')}`;
}
export async function readBoundedResponse(response, limit, { signal, onProgress, total = null } = {}) {
  if (!response.ok) throw new Error(response.status === 401 || response.status === 403
    ? 'This repository or file was not found, or access is required. Check the address and your Hugging Face access, then select a local download if needed.'
    : response.status === 404 ? 'This repository or file was not found. Check the model ID, revision and file path.'
    : response.status === 429 ? 'Hugging Face rate limit reached. Try again later or use a local download.'
    : `Hugging Face request failed with HTTP ${response.status}.`);
  const declared = response.headers.get('content-length');
  if (declared != null && /^\d+$/.test(declared) && Number(declared) > limit) throw new Error('Download exceeds the size limit. Use the local CLI or select a downloaded package.');
  if (!response.body) throw new Error('Hugging Face returned an empty response.');
  const reader = response.body.getReader(); const parts = []; let size = 0;
  const abort = () => { void reader.cancel(signal?.reason).catch(() => {}); };
  signal?.addEventListener('abort', abort, { once: true });
  try {
    while (true) {
      signal?.throwIfAborted();
      const { value, done } = await reader.read();
      signal?.throwIfAborted();
      if (done) break;
      size += value.byteLength;
      if (size > limit) throw new Error('Download exceeds the size limit. Use the local CLI or select a downloaded package.');
      parts.push(value); onProgress?.({ loaded: size, total });
    }
  } finally {
    signal?.removeEventListener('abort', abort);
    await reader.cancel().catch(() => {}); reader.releaseLock();
  }
  const result = new Uint8Array(size); let offset = 0;
  for (const part of parts) { result.set(part, offset); offset += part.length; }
  return result;
}
export async function discoverHuggingFace(input, { fetchImpl = fetch, signal = AbortSignal.timeout(30000), headers = {} } = {}) {
  const requested = parseHuggingFaceInput(input);
  const url = `https://huggingface.co/api/models/${requested.repository}/revision/${encodeURIComponent(requested.revision)}?blobs=true`;
  const response = await fetchImpl(url, { signal, headers, credentials: 'omit', redirect: 'error' });
  const bytes = await readBoundedResponse(response, 4 * 1024 * 1024, { signal });
  const data = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
  if (!COMMIT.test(data.sha) || (COMMIT.test(requested.revision) && data.sha !== requested.revision)
    || (data.id && data.id.toLowerCase() !== requested.repository.toLowerCase())
    || !Array.isArray(data.siblings) || data.siblings.length > 20000) throw new Error('Hugging Face returned an inconsistent repository identity or file list.');
  const seen = new Set();
  const files = data.siblings.map(row => {
    const name = hfSafePath(row.rfilename);
    if (seen.has(name)) throw new Error('Hugging Face returned duplicate file paths.');
    seen.add(name);
    const size = row.size ?? row.lfs?.size ?? null;
    if (size !== null && (!Number.isSafeInteger(size) || size < 0)) throw new Error('Hugging Face returned an invalid file size.');
    const sha256 = row.lfs?.sha256 ?? null;
    if (sha256 !== null && !/^[a-f0-9]{64}$/.test(sha256)) throw new Error('Hugging Face returned an invalid file digest.');
    return { path: name, size, sha256 };
  });
  const models = files.filter(row => MODEL.test(row.path));
  if (requested.file && !models.some(row => row.path === requested.file)) throw new Error('The linked model file is missing or its format is unsupported.');
  if (!models.length) throw new Error('No supported model files were found. Select an ONNX, TFLite, GGUF, SafeTensors or other supported export.');
  return { repository: requested.repository, requested_revision: requested.revision, revision: data.sha, selected: requested.file, files, models, gated: Boolean(data.gated), private: Boolean(data.private), license: typeof data.cardData?.license === 'string' ? data.cardData.license.slice(0,256) : null, base_model: typeof data.cardData?.base_model === 'string' ? data.cardData.base_model.slice(0,256) : null, base_model_relation: typeof data.cardData?.base_model_relation === 'string' ? data.cardData.base_model_relation.slice(0,64) : null };
}
export function hfCompanionPaths(catalog, primary) {
  const directory = primary.includes('/') ? primary.slice(0, primary.lastIndexOf('/') + 1) : '';
  return HF_CONFIG_FILES.map(name => directory + name).filter(name => catalog.files.some(row => row.path === name));
}
