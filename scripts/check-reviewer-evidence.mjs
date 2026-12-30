import Ajv2020 from 'ajv/dist/2020.js';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {readFile,writeFile} from 'node:fs/promises';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {buildReviewerRecord,reviewDeclarationsTemplate} from '../web/lib/reviewer-evidence.js';
import {reviewCsv,reviewTables,reviewerHtml,reviewXlsx,reviewDocx,reviewBundle} from '../web/lib/reviewer-exports.js';
import {linkReceipts,validateReceiptChain} from '../web/lib/receipt-chain.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {isPrivateSourcePath} from './public-source-policy.mjs';
await initializeNumericalWasm();
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const session=await read('web/guides/compare-model-artifacts/examples/fine-tuned/evidence.json');
const receipt=session.entries[0].receipt;
const envelope=await read('reference/cyclonedx/1.7/examples/mobilenet-v2-quant/deepbom_artifact_evidence_envelope.json');
const expected=await read('web/evaluate/quality/validation-kit/expected.json');for(const [name,sha]of Object.entries(expected.fixtures))assert.equal(createHash('sha256').update(await readFile('web/evaluate/quality/validation-kit/'+name)).digest('hex'),sha);
const artifactIr=await read('reference/cyclonedx/1.7/examples/mobilenet-v2-quant/deepbom_artifact_ir.json');
const irReview=buildReviewerRecord([artifactIr]);const graphFact=irReview.facts.find(f=>f.label==='Serialized graph scope');
assert.equal(graphFact.value.operators,artifactIr.graph.operators.length);assert.equal(graphFact.value.scopes,artifactIr.graph.scopes.length);
assert.equal(irReview.renderer.projection_version,'1.1.0');
const original=canonicalJson(session),record=buildReviewerRecord([{name:'comparison.json',document:session},{name:'artifact.json',document:envelope}]);
assert.equal(canonicalJson(session),original,'source remains untouched');
const ajv=new Ajv2020({strict:false});const validate=ajv.compile(await read('docs/schemas/deepbom-reviewer-record-v1.schema.json'));assert(validate(record),JSON.stringify(validate.errors));
assert.equal(record.policies.length,2);assert.equal(record.policies.find(p=>p.policy.profile==='weights_only').decision,'pass');
assert.equal(record.changes[0].status,receipt.status);assert.equal(record.organization_decisions.release_authorization,null);
assert(record.facts.every(f=>['observed','declared','derived','gap'].includes(f.information_type)&&f.source.document_sha256&&f.source.json_pointer&&f.limitation));
const decl=reviewDeclarationsTemplate();decl.product='=HYPERLINK("https://example.invalid")';decl.module='<script>alert(1)</script>';
const annotated=buildReviewerRecord([envelope],{declaration:decl});assert(!reviewerHtml(annotated).includes('<script>'));
assert(reviewCsv([['Test'],['=1+1'],['\t@SUM(1)']]).includes("'=1+1"));
assert.equal(annotated.declarations.information_type,'declared');assert.equal(reviewTables(annotated).intake[1][5],'');assert.equal(reviewTables(annotated).facts[1][4],annotated.facts[0].method);
const badPolicy=structuredClone(session);badPolicy.changes.policies.weights_only.checks[0].status='block';assert.throws(()=>buildReviewerRecord([badPolicy]));
for(const document of [{}, {...receipt, status:'consistent'}, {...envelope,envelope_sha256:'0'.repeat(64)}])assert.throws(()=>buildReviewerRecord([document]));
const changed=structuredClone(receipt);changed.candidate.sha256='e'.repeat(64);delete changed.receipt_sha256;changed.receipt_sha256=sha256TextHex(canonicalJson(changed));
const broken=linkReceipts([receipt,changed]);assert.equal(broken.status,'broken');assert.equal(broken.steps[1].continuity,'artifact_mismatch');validateReceiptChain(broken);
assert.equal(buildReviewerRecord([broken]).changes.length,2);
const altered=structuredClone(broken);altered.steps[1].previous_receipt_sha256='f'.repeat(64);assert.throws(()=>validateReceiptChain(altered));
assert.throws(()=>linkReceipts([receipt,receipt]));
const next=structuredClone(changed);next.baseline.sha256=receipt.candidate.sha256;delete next.receipt_sha256;next.receipt_sha256=sha256TextHex(canonicalJson(next));
const linked=linkReceipts([next],{previous:linkReceipts([receipt])});assert.equal(linked.status,'linked_in_supplied_order');assert.match(linked.boundary,/No creation chronology/);validateReceiptChain(linked);assert(ajv.compile(await read('docs/schemas/deepbom-receipt-chain-v1.schema.json'))(linked));
for(const name of ['.private-standards/manifest.json','.private-standards/originals/iso/source.pdf'])assert(isPrivateSourcePath(name));
assert.throws(()=>buildReviewerRecord([envelope],{declaration:{schema:'deepbom.review_declarations.v1',release_approved:true}}));
const cdx=await read('web/search/data/boms/ac2d5f3a3fe89ead1ecd854323701bfe942b735b6f97a31ea14851f8de915399.cdx.json');if(cdx){const imported=buildReviewerRecord([cdx]);assert(imported.artifacts.length);assert.equal(reviewTables(imported).intake[1][1],String(imported.artifacts[0].supplier_declared??''));assert(imported.facts.every(f=>f.information_type==='declared'||f.information_type==='gap'));}
const upperBom=structuredClone(cdx);const model=upperBom.metadata?.component??upperBom.components[0];const upperHash=model.hashes.find(h=>h.alg==='SHA-256');upperHash.content=upperHash.content.toUpperCase();
const originalUpper=canonicalJson(upperBom),upperRecord=buildReviewerRecord([upperBom]);assert.equal(upperRecord.artifacts[0].sha256,upperHash.content.toLowerCase());assert.equal(canonicalJson(upperBom),originalUpper,'BOM case normalization preserves original claims');
// Unbound notes cannot leak across artifact identities; competing source declarations remain separate.
const claims=structuredClone(cdx),modelClaims=claims.metadata?.component??claims.components[0];
modelClaims.supplier={name:'Conflicting supplier'};modelClaims.version='different revision';
modelClaims.externalReferences=[{type:'distribution',url:'https://example.invalid/model.onnx'}];
const unbound=reviewDeclarationsTemplate();unbound.supplier='Do not assign to every model';unbound.source_url='https://example.invalid/unbound';unbound.license='Unbound license';
for(const docs of [[cdx,claims,envelope],[claims,cdx,envelope]]){
 const reviewed=buildReviewerRecord(docs,{declaration:unbound}),tables=reviewTables(reviewed);
 const artifact=reviewed.artifacts.find(a=>a.sha256===(modelClaims.hashes.find(h=>h.alg==='SHA-256').content.toLowerCase()));
 assert.equal(artifact.declaration_sources.length,2);assert.equal(artifact.supplier_declared,undefined);
 assert.match(tables.inventory.find(row=>row[2]===artifact.sha256)[4],/Conflicting source/);
 assert(tables.intake.some(row=>row[1]==='Conflicting supplier'&&row[2].includes('https://example.invalid/model.onnx')));
 assert(!JSON.stringify(tables.inventory).includes(unbound.supplier));assert(!JSON.stringify(tables.intake).includes(unbound.source_url));
 assert(JSON.stringify(tables.review_context).includes(unbound.supplier));
 for(const rows of Object.values(tables))for(const row of rows)assert.equal(row.length,rows[0].length,'table column mismatch');
 for(const row of tables.intake.slice(1).filter(row=>row[11])){
  const source=docs.find(d=>sha256TextHex(canonicalJson(d))===row[11]);assert(source);
  let value=source;for(const key of row[12].slice(1).split('/'))value=value[key.replaceAll('~1','/').replaceAll('~0','~')];assert(value,'intake source pointer resolves');
 }
 const html=reviewerHtml(reviewed);for(const title of ['Supplier intake and SOUP worksheet','Risk-management inputs','Statement of Applicability worksheet','Evidence gaps and unassessed scope'])assert(html.includes(title));
}
await writeFile('/tmp/deepbom-review-test.xlsx',new Uint8Array(await reviewXlsx(record).arrayBuffer()));
await writeFile('/tmp/deepbom-review-test.docx',new Uint8Array(await reviewDocx(record).arrayBuffer()));
await writeFile('/tmp/deepbom-review-test.zip',new Uint8Array(await(await reviewBundle(record,[{document:session},{document:envelope}])).arrayBuffer()));
console.log('Reviewer evidence: source preservation, digest rejection, declared annotations, CSV/HTML escaping, continuity/gap/duplicate checks and export generation passed.');

const oracle=await read('web/evaluate/quality/validation-kit/example-field-oracles.json');
assert.equal(oracle.runner_sha256,createHash('sha256').update(await readFile('web/evaluate/quality/validation-kit/field-oracles.py')).digest('hex'));
assert.equal(oracle.fixture_manifest_sha256,createHash('sha256').update(await readFile('web/evaluate/quality/validation-kit/expected.json')).digest('hex'));
assert.equal(oracle.summary.artifacts,oracle.records.length);
assert.equal(oracle.summary.checks,oracle.records.flatMap(r=>r.checks).length);
assert.equal(oracle.summary.mismatches,oracle.records.flatMap(r=>r.checks).filter(c=>c.status!=='pass').length);
for(const row of oracle.records){assert.equal(row.sha256,expected.fixtures[row.fixture]);for(const check of row.checks)assert.equal(check.status,canonicalJson(check.expected)===canonicalJson(check.observed)?'pass':'mismatch');}
for(const table of ['intake','risk_inputs','soa','evidence_gaps']){
 const r=spawnSync(process.execPath,['bin/deepbom.mjs','review','web/guides/compare-model-artifacts/examples/fine-tuned/evidence.json','--format','csv','--table',table],{encoding:'utf8',timeout:30000,maxBuffer:16*1024*1024});
 assert.equal(r.status,0,r.stderr);assert(r.stdout.startsWith('\ufeff"'));assert(r.stdout.includes(reviewTables(buildReviewerRecord([session]))[table][0][0]));
}
for(const args of [['--format','json','--table','intake'],['--format','csv','--table','__proto__'],['--format','csv','--table','missing']]){
 const r=spawnSync(process.execPath,['bin/deepbom.mjs','review','web/guides/compare-model-artifacts/examples/fine-tuned/evidence.json',...args],{encoding:'utf8',timeout:30000});assert.equal(r.status,1);assert(!r.stdout.trim());
}
console.log('Reviewer worksheets: provenance conflicts, graph counts, named CSV exports, oracle-report bindings and negative CLI selection passed.');
