// Same-origin page adapter. Acquisition and calculation stay in the existing UI.
const eventName = 'deepbom:browser-workspace';
export function publishBrowserWorkspace(adapter, doc = document) {
  doc.addEventListener(eventName, event => {
    const call = event.detail;
    if (!call || !['state', 'read', 'run'].includes(call.operation) || typeof call.resolve !== 'function') return;
    try { call.resolve(adapter[call.operation](call.input)); } catch (error) { call.reject(error); }
  });
}
export function requestBrowserWorkspace(doc, operation, input) {
  return new Promise((resolve, reject) => {
    if (!doc) { reject(new Error('The comparison workspace is still loading.')); return; }
    let answered = false;
    doc.dispatchEvent(new CustomEvent(eventName, { detail: { operation, input,
      resolve: value => { answered = true; resolve(value); }, reject: error => { answered = true; reject(error); } } }));
    if (!answered) reject(new Error('The comparison workspace is still loading. Check its status and try again.'));
  });
}
export function evidencePage(rows, offset = 0, limit = 20) {
  return { total_rows: rows.length, offset, next_offset: offset + limit < rows.length ? offset + limit : null,
    rows: rows.slice(offset, offset + limit) };
}
export function boundBrowserResult(value) {
  const json = JSON.stringify(value);
  if (new TextEncoder().encode(json).length > 65536) throw new Error('Evidence exceeds 64 KiB. Request fewer rows or download the full evidence in the page.');
  return JSON.parse(json);
}
