import {downloadBlob} from './download.js';
import {createZipBlob} from './zip.js';
import {zipTextFile} from './report-utils.js';
import {DEPENDENCY_TRACK_UPLOAD, INTEGRATION_README} from './bom-integration-delivery.js';
const api = () => import('./bom-integration.js');

export function mountBomIntegration(container, {getModelDocument, isReady = () => true, getIdentity = () => null, relationship = 'inventory', observePreparation = () => () => {}, deliver = (blob, name) => downloadBlob(name, blob)} = {}) {
  if (!container) return {render() {}};
  const el = (tag, text) => { const node = document.createElement(tag); if (text) node.textContent = text; return node; };
  container.classList.add('bom-integration');
  const style = el('style');
  style.textContent = '.bom-integration{margin-block:16px;padding:16px;border:1px solid color-mix(in srgb,currentColor 22%,transparent);border-radius:10px}.bom-integration h3{margin:0 0 8px}.bom-integration p{font-size:13px;line-height:1.5;overflow-wrap:anywhere}.bom-integration .bom-integration-actions{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.bom-integration button,.bom-integration select{max-width:100%;padding:8px 10px;font:inherit;color:inherit;background:transparent;border:1px solid color-mix(in srgb,currentColor 35%,transparent);border-radius:6px}.bom-integration button:disabled{opacity:.5}.bom-integration label{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:13px}.bom-integration :focus-visible{outline:2px solid currentColor;outline-offset:3px}';
  const title = el('h3', 'Add this model to your product BOM');
  const help = el('p', 'Choose an existing CycloneDX JSON BOM (1.4–1.7, up to 8 MiB). Download a combined 1.7 BOM for your BOM management tool. Processing stays in this browser.');
  const input = el('input'); input.type = 'file'; input.accept = '.json,application/json'; input.hidden = true; input.setAttribute('aria-label', 'Product CycloneDX BOM'); input.dataset.action = 'product-bom-file';
  const choose = el('button', 'Choose product BOM'), clear = el('button', 'Clear product BOM');
  const download = el('button', 'Download merged BOM'), pack = el('button', 'Download integration ZIP');
  for (const [button, action] of [[choose,'choose-product-bom'],[clear,'clear-product-bom'],[download,'download-merged-bom'],[pack,'download-integration-zip']]) { button.type = 'button'; button.dataset.action = action; }
  const select = el('select'); select.setAttribute('aria-label', 'Model relationship to product');
  for (const [value, text] of [['inventory','Inventory component'],['dependency','Declared product dependency']]) { const option = el('option', text); option.value = value; select.append(option); }
  select.value = relationship === 'dependency' ? 'dependency' : 'inventory';
  const label = el('label', 'Add as'); label.append(select);
  const actions = el('div'); actions.className = 'bom-integration-actions'; actions.append(choose, input, clear, label, download, pack);
  const status = el('p', 'Choose a product BOM after analyzing a model.'); status.role = 'status'; status.setAttribute('aria-live', 'polite'); status.dataset.action = 'bom-integration-status';
  const note = el('p', 'The ZIP includes the original model BOM, merge receipt and an optional Dependency-Track upload script. Review it before sending; no server connection is made here.');
  const guide = el('a', 'BOM integration guide'); guide.href = 'https://deepbom.org/guides/reference/bom-integration/'; note.append(' ', guide);
  container.append(style, title, help, actions, status, note);
  let source = null, busy = false, revision = 0;
  const setStatus = text => { status.textContent = text; };
  function render() { choose.disabled = !isReady() || busy; input.disabled = choose.disabled; clear.disabled = !source && !busy; select.disabled = busy; download.disabled = pack.disabled = !source || busy || !isReady(); }
  choose.onclick = () => input.click();
  clear.onclick = () => { revision++; source = null; busy = false; input.value = ''; setStatus('Product BOM cleared.'); render(); };
  async function loadFile(fileOrPromise) {
    const turn = ++revision; source = null;
    busy = true; render(); setStatus('Validating product BOM…');
    try {
      const file = await fileOrPromise; if (!file) return false;
      const {BOM_MERGE_LIMIT, parseIntegrationBom} = await api();
      if (file.size > BOM_MERGE_LIMIT) throw Error('Product BOM exceeds 8 MiB.');
      const text = new TextDecoder('utf-8', {fatal:true}).decode(await file.arrayBuffer());
      const bom = await parseIntegrationBom(text);
      if (turn !== revision) return;
      source = text; setStatus(file.name + ' · CycloneDX ' + bom.specVersion + ' · ready to add the current model.');return true;
    } catch (error) { if (turn === revision) setStatus(error.message); }
    finally { if (turn === revision) { busy = false; render(); } }
  }
  input.onchange = () => loadFile(input.files?.[0]);
  async function prepare(archive) {
    if (!source || busy || !isReady()) return;
    const turn = ++revision, identity = getIdentity(), selected = source, recordPrepared = observePreparation();
    busy = true; render(); setStatus('Validating and merging model evidence…');
    try {
      const {mergeModelBom, integrationFiles} = await api();
      const result = await mergeModelBom(selected, await getModelDocument(), {relationship: select.value});
      if (turn !== revision || identity !== getIdentity() || !isReady()) throw Error('Model or product BOM changed. Retry with the current selection.');
      const files = integrationFiles(result);
      const blob = archive ? createZipBlob(Object.entries({...files, 'README.md':INTEGRATION_README, 'upload-dependency-track.sh':DEPENDENCY_TRACK_UPLOAD}).map(([name,text])=>zipTextFile(name,text)))
        : new Blob([files['product.cdx.json']], {type:'application/vnd.cyclonedx+json; version=1.7'});
      await deliver(blob, archive ? 'deepbom-bom-integration.zip' : 'product.cdx.json');
      recordPrepared();
      if (turn === revision) setStatus('Prepared CycloneDX 1.7 · model SHA-256 ' + result.receipt.artifact_sha256 + ' · ' + (select.value === 'dependency' ? 'declared dependency' : 'inventory component') + '. Original model evidence is preserved.');
    } catch (error) { if (turn === revision) setStatus(error.message); }
    finally { if (turn === revision) { busy = false; render(); } }
  }
  download.onclick = () => prepare(false); pack.onclick = () => prepare(true);
  render(); return {render,loadFile,prepare};
}
