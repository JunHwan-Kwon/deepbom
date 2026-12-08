import assert from 'node:assert/strict';
import {readFile, writeFile, mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {PUBLIC_PRODUCT_CONTRACTS} from '../web/lib/public-product-contracts.js';
import {MODEL_FORMAT_ADAPTERS} from '../web/lib/model-file.js';
import {INSPECTION_REFERENCE} from '../config/inspection-reference.mjs';

const check = process.argv.includes('--check');
assert(process.argv.slice(2).every(arg => arg === '--check'), 'Only --check is supported');
const hash = value => createHash('sha256').update(value).digest('hex');
const esc = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const link = file => `https://github.com/JunHwan-Kwon/deepbom/blob/main/${file}`;
const reference = async file => ({path:file, sha256:hash(await readFile(file)), url:link(file)});
const maturity = PUBLIC_PRODUCT_CONTRACTS.format_maturity;
assert.deepEqual(Object.keys(INSPECTION_REFERENCE).sort(), maturity.map(row=>row.format).sort(), 'Every advertised format needs documentation ownership');
const rows = [];
for (const contract of maturity) {
  const adapter = MODEL_FORMAT_ADAPTERS[contract.format], refs = INSPECTION_REFERENCE[contract.format];
  assert(adapter && refs.sources.length && refs.checks.length);
  rows.push({...contract, label:adapter.label, extensions:adapter.extensions,
    sources:await Promise.all(refs.sources.map(reference)), checks:await Promise.all(refs.checks.map(reference))});
}
const catalog = {schema:'deepbom.inspection_reference.v1',
  scope:'Current source contracts. Linked checks are reproduction commands, not execution receipts or installed-package qualification.',
  basis:await Promise.all(['web/lib/public-product-contracts.js','web/lib/model-file.js','config/inspection-reference.mjs','scripts/generate-inspection-reference.mjs'].map(reference)),
  formats:rows};
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Inspection reference | DEEPBOM Documentation</title><meta name="description" content="Format-by-format inspection scope, maturity, implementation sources and reproducible checks, generated from DEEPBOM contracts."><link rel="canonical" href="https://deepbom.org/guides/inspectors/"><link rel="stylesheet" href="/evaluate/evaluation.css"></head><body class="agent-guide"><main class="brief-main">
<p class="eyebrow">Inspection reference</p><h1>Know what each inspector checks.</h1><p class="lede">Read the format contract, follow its implementation and reproduce the relevant checks. Support is specific to the serialized evidence and the selected analysis depth.</p>
<div class="docs-note"><strong>Generated from executable contracts.</strong> Maturity and boundaries come from the same product contract used by capability discovery. Source and check SHA-256 values are available in the <a href="catalog.json">downloadable catalog</a>. A linked check is not a passed validation receipt. Repository links show current main; use the recorded hashes when comparing revisions.</div>
<h2 id="choose">Choose an inspector</h2><table><thead><tr><th>Format</th><th>Parser maturity</th><th>Serialized graph</th><th>Quantization scope</th></tr></thead><tbody>${rows.map(row=>`<tr><td><a href="#${row.format}">${esc(row.label)}</a></td><td>${esc(row.parser)}</td><td>${esc(row.serialized_graph)}</td><td>${esc(row.quantization)}</td></tr>`).join('')}</tbody></table>
<p><code>stable</code> describes the declared contract; it does not promise that every operator or encoding is understood. <code>preview</code> requires particular attention to fixtures and limitations. <code>not_applicable</code> means the container does not represent that evidence; <code>not_assessed</code> means this path makes no assessment. More specific states describe the bounded operation. See <a href="/guides/reference/formats/">formats and package closure</a>.</p>
${rows.map(row=>`<h2 id="${row.format}">${esc(row.label)}</h2><p><strong>Inputs:</strong> ${row.extensions.length ? row.extensions.map(esc).join(', ') : 'identified TensorFlow protobuf (.pb)'}. <strong>Overall:</strong> ${esc(row.overall)}. <strong>Placement:</strong> ${esc(row.execution_placement)}.</p><p>${esc(row.interpretation_boundary)}</p><p><strong>Implementation entry points:</strong> ${row.sources.map(ref=>`<a href="${ref.url}">${esc(ref.path)}</a>`).join(' · ')}.</p><p><strong>Reproduce focused checks from a source checkout:</strong></p><pre><code>${row.checks.map(ref=>`node ${esc(ref.path)}`).join('\n')}</code></pre>`).join('\n')}
<h2 id="depth">Structure, stored values and reconstructed weights</h2><p>Format recognition does not imply a full payload scan. Read the recorded byte and tensor coverage. SafeTensors integer codes and decoded quantized weights are distinct observations. Unknown architecture or quantization declarations remain recorded even when semantic rules are unavailable. See <a href="/guides/receipts/">receipt interpretation</a>, <a href="/guides/reference/calculations/">calculation contracts</a> and <a href="/guides/numerical-evidence/">numerical evidence</a>.</p>
<p>The source-checkout full-payload tools are a separate inspection path with their own producer and dependency pins. Their results do not imply that an installed CLI or browser performed the same scan. Follow the <a href="https://github.com/JunHwan-Kwon/deepbom/blob/main/docs/FULL_PAYLOAD_INSPECTION.md">full-payload procedure</a>.</p>
<h2 id="contribute">Add or correct a contract</h2><p>Start with the <a href="/guides/project/#change-method">change method</a>: a minimal artifact, an independent expected result, explicit unsupported cases, shared implementation, focused regressions and a documented output contract. Regenerate this page when the implementation or checks change.</p>
</main></body></html>
`;
for (const [file, value] of [['web/guides/inspectors/catalog.json', JSON.stringify(catalog,null,2)+'\n'], ['web/guides/inspectors/index.html',html]]) {
  if (check) assert.equal(await readFile(file,'utf8'), value, `Stale ${file}; run node scripts/generate-inspection-reference.mjs`);
  else {await mkdir('web/guides/inspectors',{recursive:true});await writeFile(file,value);}
}
console.log(`${check?'Verified':'Generated'} inspection reference: ${rows.length} formats; source-bound contracts and check entry points.`);
