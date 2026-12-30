// Shared presentation only; validators retain their exact errors and verdicts.
export function reportImportFailure(status, error, kind) {
 status.textContent = `This file could not be opened as a DEEPBOM ${kind}. Select the original JSON export or try the example.`;
 const details = status.parentNode.querySelector('[data-import-error]') || document.createElement('details');
 details.dataset.importError = ''; details.open = false;
 const summary = document.createElement('summary'); summary.textContent = 'Technical details';
 const pre = document.createElement('pre'); pre.textContent = error?.message || String(error);
 details.replaceChildren(summary, pre); status.after(details);
}
export async function reportExample(kind) {
 const response = await fetch(`/web/samples/${kind}-report-example.json`);
 if (!response.ok) throw Error(`Example download failed (${response.status})`);
 return new File([await response.blob()], `${kind}-example.json`, {type:'application/json'});
}
export function readableStatus(value) {
 const text = String(value ?? 'not recorded').replaceAll('_',' ');
 return text[0]?.toUpperCase() + text.slice(1);
}
export function evidenceCheckSummary(row, documents = []) {
 const parts = [row.population || row.id || row.ref?.kind || 'Evidence', row.metric].filter(Boolean);
 if (row.before != null && row.after != null) parts.push(`${row.before} → ${row.after} ${row.unit || ''} (change ${row.delta_exact ?? row.delta ?? 'not assessed'})`);
 const protocol = documents.find(d=>d.schema==='deepbom.evaluation_protocol.v1');
 const metric = protocol?.metrics?.find(m=>m.id===row.metric);
 if (metric) parts.push(`Allowed regression ${metric.max_regression} ${metric.unit}; ${metric.higher_is_better?'higher':'lower'} is better`);
 parts.push(readableStatus(row.status),row.reason);
 if (row.rule_id) parts.push(`${row.rule_id} v${row.rule_version}`);
 return parts.filter(Boolean).join(' · ');
}
