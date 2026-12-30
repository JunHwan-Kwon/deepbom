import Ajv2020 from 'ajv/dist/2020.js';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdtemp,mkdir,symlink,rm} from 'node:fs/promises';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {buildReviewerRecord,reviewDeclarationsTemplate,attachReviewerFileChecks,reviewerReceiptChain} from '../web/lib/reviewer-evidence.js';
import {reviewCsv,reviewTables,reviewerMarkup,reviewerHtml,reviewXlsx,reviewDocx,reviewBundle} from '../web/lib/reviewer-exports.js';
import {linkReceipts,validateReceiptChain} from '../web/lib/receipt-chain.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {reviewerDeliverables} from '../web/lib/reviewer-deliverables.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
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
assert.equal(irReview.renderer.projection_version,'1.1.4');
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

// Projections own their objects: editing an attachment must not alter source IR,
// another record, or the shared standards crosswalk.
const sourceSnapshot=canonicalJson(artifactIr),detached=buildReviewerRecord([artifactIr]);
const pristine=buildReviewerRecord([artifactIr]),pristineBytes=canonicalJson(pristine);
detached.facts.find(f=>f.label==='Artifact members').value.members[0].path='edited-review';
detached.crosswalk[0].supplies='edited-crosswalk';
assert.equal(canonicalJson(artifactIr),sourceSnapshot);
assert.equal(canonicalJson(buildReviewerRecord([artifactIr])),pristineBytes);
const checkedCopy=attachReviewerFileChecks(pristine,[]);
checkedCopy.facts.find(f=>f.label==='Artifact members').value.members[0].path='edited-check';
assert.equal(canonicalJson(pristine),pristineBytes);
const detachedExports=reviewerDeliverables(pristine);
detachedExports['release-identities.json'].artifacts[0].source_documents.push('edited-source');
detachedExports['predetermined-change.json'].declarations.values.product='edited-plan';
assert.equal(canonicalJson(pristine),pristineBytes);

// All three BOM formats reject contradictory identities within one component.
const spdx2=buildSpdxArtifactDocument(envelope,{version:'2.3',generatedAt:'2026-12-30T00:00:00Z'});
assert.equal(buildReviewerRecord([spdx2]).artifacts[0].sha256,envelope.identity.sha256,'SPDX 2.3 model annotation round trip');
const genericSpdx=structuredClone(spdx2);delete genericSpdx.annotations;assert.equal(buildReviewerRecord([genericSpdx]).artifacts.length,0,'generic FILE package is not inferred to be an AI model');
const mismatchedSpdx=structuredClone(spdx2);mismatchedSpdx.packages[0].checksums[0].checksumValue='e'.repeat(64);assert.throws(()=>buildReviewerRecord([mismatchedSpdx]),/does not bind/);
const modifiedAnnotation=structuredClone(spdx2),annotation=JSON.parse(modifiedAnnotation.annotations[0].comment);annotation.identity.sha256='e'.repeat(64);modifiedAnnotation.annotations[0].comment=JSON.stringify(annotation);assert.throws(()=>buildReviewerRecord([modifiedAnnotation]),/does not match/);
const spdx3=buildSpdxArtifactDocument(envelope,{version:'3.0.1',generatedAt:'2026-12-30T00:00:00Z'});
for(const [document,standard,checks,valueField]of [
 [structuredClone(cdx),'cyclonedx-1.7',d=>(d.metadata?.component??d.components[0]).hashes,'content'],
 [spdx2,'spdx-2.3',d=>d.packages[0].checksums,'checksumValue'],
 [spdx3,'spdx-3.0.1',d=>d['@graph'].find(e=>e.software_primaryPurpose==='model').verifiedUsing,'hashValue']
]){
 const list=checks(document),sha=list.find(h=>h.alg==='SHA-256'||h.algorithm==='SHA256'||h.algorithm==='sha256');
 assert(sha);list.push({...sha,[valueField]:'f'.repeat(64)});validateStandardBom(document,standard);
 assert.throws(()=>buildReviewerRecord([document]),/conflicting SHA-256/);
 list.at(-1)[valueField]=sha[valueField].toUpperCase();
 assert.equal(buildReviewerRecord([document]).artifacts[0].sha256,sha[valueField].toLowerCase());
}
// Browser row caps cover every table; full HTML and workbook data keep all rows.
const many=structuredClone(pristine);many.facts=Array.from({length:85},(_,i)=>({...pristine.facts[0],id:'large-'+i,group:'H',label:'large-fact-'+i}));
const bounded=reviewerMarkup(many,{limit:40});
for(const body of bounded.matchAll(/<tbody>(.*?)<\/tbody>/gs))assert((body[1].match(/<tr>/g)||[]).length<=40);
assert(bounded.includes('Showing 40 of 85 rows'));assert(!bounded.includes('large-fact-84'));
assert(reviewerHtml(many).includes('large-fact-84'));assert.equal(reviewTables(many).facts.length,86);
console.log('Reviewer ownership, conflicting identity rejection across three BOM formats, and bounded screen/full export parity passed.');

const cliSpdx='/tmp/deepbom-review-spdx23-roundtrip.json';
await writeFile(cliSpdx,JSON.stringify(buildSpdxArtifactDocument(envelope,{version:'2.3',generatedAt:'2026-12-30T00:00:00Z'})));
const cliRoundTrip=spawnSync(process.execPath,['bin/deepbom.mjs','review',cliSpdx],{encoding:'utf8',timeout:30000,maxBuffer:16*1024*1024});
assert.equal(cliRoundTrip.status,0,cliRoundTrip.stderr);assert.equal(JSON.parse(cliRoundTrip.stdout).artifacts[0].sha256,envelope.identity.sha256);

// Parse real OOXML using an independent XML parser, including XML noncharacters
// and Unicode pairs crossing the Word/Excel display abbreviation boundaries.
const officeRecord=structuredClone(pristine);
officeRecord.declarations.values.product='Before\ufffeafter\u0001';
officeRecord.facts[0].value='x'.repeat(31999)+'😀 tail';
officeRecord.facts[1].value='y'.repeat(3999)+'😀 tail';
officeRecord.facts[2].value='\ufffe'.repeat(6000);
for(const [ext,render] of [['docx',reviewDocx],['xlsx',reviewXlsx]])await writeFile('/tmp/deepbom-review-unicode.'+ext,new Uint8Array(await render(officeRecord).arrayBuffer()));
const xmlCheck=spawnSync('python3',['-c',`from zipfile import ZipFile
import xml.etree.ElementTree as ET
for ext in ('docx','xlsx'):
 with ZipFile('/tmp/deepbom-review-unicode.'+ext) as z:
  parts=[z.read(name) for name in z.namelist() if name.endswith(('.xml','.rels'))]
  for part in parts:
   tree=ET.fromstring(part)
   if ext=='xlsx':
    for cell in tree.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t'):
     assert len((cell.text or '').encode('utf-16-le'))//2 <= 32767, 'Excel cell limit after escape expansion'
  text=b''.join(parts).decode('utf-8')
  assert 'Before'+chr(92)+'uFFFEafter'+chr(92)+'u0001' in text
  assert chr(0xFFFD) not in text
print('Office XML and Unicode preservation checks passed.')`],{encoding:'utf8',timeout:30000});
assert.equal(xmlCheck.status,0,xmlCheck.stderr);console.log(xmlCheck.stdout.trim());

// Unicode boundaries must not turn valid names/metadata into invalid canonical JSON.
const unicodeName='x'.repeat(255)+'😀.json';
const unicodeReview=buildReviewerRecord([{name:unicodeName,document:receipt}]);
assert.equal(unicodeReview.sources[0].name,'x'.repeat(255));
assert.throws(()=>buildReviewerRecord([{name:'bad\ud800',document:receipt}]),/unpaired surrogate/);

// Embedded evidence has identical admission whether standalone or in a session.
const resealDiff=d=>{delete d.semantic_diff_sha256;d.semantic_diff_sha256=sha256TextHex(canonicalJson(d));};
for(const [key,valid]of [['weight_lineage',receipt],['change_policy',session.changes.policies.weights_only]]){
 const nested=structuredClone(session);nested.changes.semantic_diff[key]=structuredClone(valid);
 if(key==='weight_lineage')nested.changes.semantic_diff[key].receipt_sha256='0'.repeat(64);
 else nested.changes.semantic_diff[key].checks[0].status='block';
 resealDiff(nested.changes.semantic_diff);
 for(const input of [nested,nested.changes.semantic_diff])assert.throws(()=>buildReviewerRecord([input]),undefined,'nested and standalone invalid evidence must both fail');
}
const nested=structuredClone(session);nested.changes.semantic_diff.weight_lineage=structuredClone(receipt);nested.changes.semantic_diff.change_policy=structuredClone(session.changes.policies.weights_only);delete nested.changes.policies;resealDiff(nested.changes.semantic_diff);
const nestedSnapshot=canonicalJson(nested),nestedRecord=buildReviewerRecord([nested]);
assert.equal(nestedRecord.policies.length,1);assert.equal(nestedRecord.changes.length,1);
assert.equal(canonicalJson(nested),nestedSnapshot);
await writeFile('/tmp/deepbom-review-nested.zip',new Uint8Array(await(await reviewBundle(nestedRecord,[nested])).arrayBuffer()));
const closure=spawnSync('python3',['-c',`import json,hashlib
from zipfile import ZipFile
with ZipFile('/tmp/deepbom-review-nested.zip') as z:
 record=json.loads(z.read('review.json'))
 manifest=json.loads(z.read('manifest.json'))
 for item in manifest['files']:
  assert hashlib.sha256(z.read(item['name'])).hexdigest()==item['sha256']
 for source in record['sources']:
  document=json.loads(z.read('sources/'+source['sha256']+'.json'))
  if source['container_sha256']:
   parent=json.loads(z.read('sources/'+source['container_sha256']+'.json'))
   for token in source['container_pointer'][1:].split('/'):
    key=token.replace('~1','/').replace('~0','~')
    parent=parent[int(key)] if isinstance(parent,list) else parent[key]
   assert parent==document
print('Nested evidence ZIP membership and source pointers passed.')`],{encoding:'utf8',timeout:30000});
assert.equal(closure.status,0,closure.stderr);console.log(closure.stdout.trim());
const nullEntry=structuredClone(session);nullEntry.entries.push(null);assert.throws(()=>buildReviewerRecord([nullEntry]),/one reference/);

// Repeated artifact identities and duplicate uploads do not erase explicit order.
const repeat=structuredClone(receipt);repeat.baseline=structuredClone(receipt.candidate);delete repeat.receipt_sha256;repeat.receipt_sha256=sha256TextHex(canonicalJson(repeat));
const repeatedChain=linkReceipts([receipt,repeat]);
assert.equal(repeatedChain.status,'linked_in_supplied_order');
assert.deepEqual(reviewerReceiptChain([repeatedChain]),repeatedChain);
assert.deepEqual(reviewerReceiptChain([repeatedChain,receipt,repeatedChain]),repeatedChain);
assert.deepEqual(reviewerReceiptChain([{document:receipt},{document:receipt}]),linkReceipts([receipt]));
assert.equal(reviewerReceiptChain([receipt,changed]).status,'broken');
const alternate=structuredClone(receipt);alternate.baseline.filename='alternate-procedure-report';delete alternate.receipt_sha256;alternate.receipt_sha256=sha256TextHex(canonicalJson(alternate));
assert.equal(reviewerReceiptChain([receipt,alternate]),null,'multiple independent reports for one pair must not imply chronology');
assert.deepEqual(reviewerReceiptChain([linkReceipts([receipt,alternate])]),linkReceipts([receipt,alternate]),'explicit steps retain caller order');
console.log('Unicode projection, nested evidence parity/source closure, repeated artifact and duplicate receipt timeline checks passed.');

const manyReceipts=Array.from({length:129},(_,i)=>{const r=structuredClone(receipt);r.candidate.sha256=(i+1).toString(16).padStart(64,'0');delete r.receipt_sha256;r.receipt_sha256=sha256TextHex(canonicalJson(r));return r;});
assert.equal(reviewerReceiptChain([linkReceipts(manyReceipts.slice(0,128)),manyReceipts[128]]),null,'the timeline step limit must not prevent reviewing multiple valid source documents');

// Duplicate selections cannot override an explicit chain, in either position.
assert.deepEqual(reviewerReceiptChain([repeat,repeatedChain]),repeatedChain);
assert.deepEqual(reviewerReceiptChain([repeat,receipt,repeatedChain,repeat]),repeatedChain);
assert.equal(reviewerReceiptChain([linkReceipts([receipt]),linkReceipts([alternate])]),null,'separate chains do not establish ordering for alternative reports');
assert.equal(reviewerReceiptChain([repeatedChain,linkReceipts([repeat,receipt])]),null,'conflicting explicit order must not be silently discarded');
const third=structuredClone(repeat);third.candidate.sha256='d'.repeat(64);delete third.receipt_sha256;third.receipt_sha256=sha256TextHex(canonicalJson(third));
assert.deepEqual(reviewerReceiptChain([repeatedChain,linkReceipts([repeat,third])]),linkReceipts([receipt,repeat,third]));
assert.equal(reviewerReceiptChain([linkReceipts([repeat,third]),repeatedChain]),null,'reversed fragments need explicit caller ordering');
assert.equal(reviewerReceiptChain([linkReceipts([receipt,third]),repeatedChain]),null,'branching parent links cannot become a linear history');

// Async bundles own one validated snapshot for all files, including sources.
const exportSource=structuredClone(session),exportRecord=buildReviewerRecord([exportSource]);
await writeFile('/tmp/deepbom-review-snapshot-expected.json',JSON.stringify(exportRecord));
const pendingBundle=reviewBundle(exportRecord,[exportSource]);
exportRecord.declarations.values.product='MUTATED_AFTER_EXPORT_STARTED';exportRecord.record_sha256='f'.repeat(64);
exportSource.entries.length=0;
await writeFile('/tmp/deepbom-review-snapshot.zip',new Uint8Array(await(await pendingBundle).arrayBuffer()));
assert.throws(()=>attachReviewerFileChecks(exportRecord,[]),/digest mismatch/,'file checks must not reseal modified review evidence');
await assert.rejects(()=>reviewBundle(exportRecord,[session]),/digest mismatch/);
let conversions=0;const originalArrayBuffer=Blob.prototype.arrayBuffer;
try{
 Blob.prototype.arrayBuffer=function(){conversions++;return originalArrayBuffer.call(this);};
 await assert.rejects(()=>reviewBundle(record,[]),/source is missing or changed/);
 assert.equal(conversions,0,'missing source must fail before Office files are generated');
}finally{Blob.prototype.arrayBuffer=originalArrayBuffer;}
const snapshotCheck=spawnSync('python3',['-c',`import json,hashlib
from zipfile import ZipFile
expected=json.load(open('/tmp/deepbom-review-snapshot-expected.json'))
with ZipFile('/tmp/deepbom-review-snapshot.zip') as z:
 r=json.loads(z.read('review.json'));m=json.loads(z.read('manifest.json'))
 assert r==expected
 assert r['record_sha256']==m['record_sha256']
 assert json.loads(z.read('declarations.json'))==r['declarations']['values']
 for name in ['release-identities.json','predetermined-change.json','log-identities.json','threat-inputs.json']:
  assert json.loads(z.read(name))['review_record_sha256']==r['record_sha256']
 for item in m['files']:
  assert hashlib.sha256(z.read(item['name'])).hexdigest()==item['sha256']
  assert b'MUTATED_AFTER_EXPORT_STARTED' not in z.read(item['name'])
 for source in r['sources']:
  document=json.loads(z.read('sources/'+source['sha256']+'.json'))
  if source['container_sha256']:
   parent=json.loads(z.read('sources/'+source['container_sha256']+'.json'))
   for token in source['container_pointer'][1:].split('/'):
    key=token.replace('~1','/').replace('~0','~')
    parent=parent[int(key)] if isinstance(parent,list) else parent[key]
   assert parent==document
print('Atomic ZIP snapshot, manifest hashes and original source closure passed.')`],{encoding:'utf8',timeout:30000});
assert.equal(snapshotCheck.status,0,snapshotCheck.stderr);console.log(snapshotCheck.stdout.trim());

// Protect all source roles through directory aliases, before generating a result.
const outputScratch=await mkdtemp('/tmp/deepbom-review-output-');
try {
 await mkdir(outputScratch+'/real');await symlink(outputScratch+'/real',outputScratch+'/alias','dir');
 const originals={'evidence.json':JSON.stringify(session),'declarations.json':JSON.stringify(reviewDeclarationsTemplate()),'chain.json':JSON.stringify(linkReceipts([receipt])),'receipt.json':JSON.stringify(next),'artifact.bin':'original model bytes'};
 for(const [name,bytes]of Object.entries(originals))await writeFile(outputScratch+'/real/'+name,bytes);
 const commands=[
  ['review','evidence.json',[], 'evidence.json'],
  ['review','evidence.json',['--declarations','declarations.json'],'declarations.json'],
  ['review','evidence.json',['--artifact','artifact.bin'],'artifact.bin'],
  ['receipts','receipt.json',['--previous','chain.json'],'chain.json']
 ];
 for(const [command,input,options,destination]of commands){
  const args=[command,outputScratch+'/real/'+input,...options.map(v=>v.startsWith('--')?v:outputScratch+'/real/'+v),'--output',outputScratch+'/alias/'+destination];
  const r=spawnSync(process.execPath,['bin/deepbom.mjs',...args],{encoding:'utf8',timeout:30000});
  assert.equal(r.status,1,r.stderr);assert.match(r.stderr,/overwrite input evidence/);assert.equal(r.stdout,'');
 }
 for(const [name,bytes]of Object.entries(originals))assert.equal(await readFile(outputScratch+'/real/'+name,'utf8'),bytes);
 const output=outputScratch+'/alias/nested/result.json';
 const valid=spawnSync(process.execPath,['bin/deepbom.mjs','review',outputScratch+'/real/evidence.json','--output',output],{encoding:'utf8',timeout:30000});
 assert.equal(valid.status,0,valid.stderr);assert.equal(JSON.parse(await readFile(output,'utf8')).schema,'deepbom.reviewer_record.v1');
}finally{await rm(outputScratch,{recursive:true,force:true});}
console.log('Review and receipt CLI: original evidence, declarations, chain and artifact aliases rejected; separate nested output accepted.');
