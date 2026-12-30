import Ajv2020 from 'ajv/dist/2020.js';
import {buildSecurityPostureEvidence} from '../web/lib/report-security-posture.js';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {buildReviewerRecord,reviewDeclarationsTemplate,attachReviewerFileChecks} from '../web/lib/reviewer-evidence.js';
import {reviewerDeliverables} from '../web/lib/reviewer-deliverables.js';
import {reviewTables,reviewerHtml,reviewBundle} from '../web/lib/reviewer-exports.js';
import {createDisclosureReview} from '../web/lib/release-disclosure.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
await initializeNumericalWasm();
const envelope=JSON.parse(await readFile('reference/cyclonedx/1.7/examples/mobilenet-v2-quant/deepbom_artifact_evidence_envelope.json','utf8'));
const session=JSON.parse(await readFile('web/guides/compare-model-artifacts/examples/fine-tuned/evidence.json','utf8'));
const untouched=canonicalJson([envelope,session]);
const mixed=structuredClone(session),extra=structuredClone(mixed.entries[0]);extra.receipt.candidate.sha256='f'.repeat(64);mixed.entries.push(extra);assert.throws(()=>buildReviewerRecord([mixed]),/one reference/);
const mismatchedDiff=structuredClone(session);mismatchedDiff.changes.semantic_diff.candidate.sha256='f'.repeat(64);assert.throws(()=>buildReviewerRecord([mismatchedDiff]),/Semantic differences/);
const declaration=reviewDeclarationsTemplate();
declaration.module='unbound review note';
const context={artifact_sha256:envelope.identity.sha256,product:'Device candidate',module:'Segmentation',module_purpose:'medical',mdai:'yes',source_reference:'QMS declaration CR-123',runtimes:[{name:'onnxruntime',version:'1.20.0',purl:'pkg:pypi/onnxruntime@1.20.0',source_reference:'Deployment manifest (user declaration)'}]};
declaration.artifact_contexts=[context];
const annotationSchema=JSON.parse(await readFile('docs/schemas/deepbom-review-declarations-v2.schema.json','utf8'));assert(new Ajv2020({strict:false}).compile(annotationSchema)(declaration));
const record=buildReviewerRecord([envelope,session],{declaration});
assert.equal(canonicalJson([envelope,session]),untouched);
const docs=reviewerDeliverables(record),bom=docs['model-inventory.cdx.json'];
validateStandardBom(bom,'cyclonedx-1.7');
assert.equal(bom.dependencies.length,1);assert.equal(bom.dependencies[0].ref,'urn:sha256:'+envelope.identity.sha256);
assert.equal(bom.components.find(c=>c.name==='onnxruntime').version,'1.20.0');
assert.equal(bom.components.filter(c=>c.type==='library').length,1);
assert(!bom.components.some(c=>c.name==='tflite'),'runtime inferred from format');
assert.equal(record.organization_decisions.medical_device_class,null);
const tables=reviewTables(record);assert.equal(tables.module_mapping.filter(row=>row[2]==='Segmentation').length,1);
assert(!tables.inventory.some(row=>row[7]==='unbound review note'),'unbound note leaked to artifact mapping');
assert(tables.inventory.slice(1).every(row=>!String(row[3]).includes('[object Object]')));
assert.equal(docs['predetermined-change.json'].assessments.length,2);
assert.equal(docs['predetermined-change.json'].organization_completion.legal_change_assessment,null);
assert(docs['log-identities.json'].identities.every(i=>i.artifact_sha256.length===64));
for(const [name,document]of Object.entries(docs))if(name!=='model-inventory.cdx.json'){
 const {document_sha256,...body}=document;assert.equal(document_sha256,sha256TextHex(canonicalJson(body)));
}
assert.match(reviewerHtml(record),/EU AI Act Annex IV attachment/);
assert.match(reviewerHtml(record),/Model-path threat review/);
for(const mutate of [
 d=>d.artifact_contexts.push(context),
 d=>d.artifact_contexts[0].artifact_sha256='f'.repeat(64),
 d=>d.artifact_contexts[0].mdai=true,
 d=>d.artifact_contexts[0].source_reference='',
 d=>d.artifact_contexts[0].runtimes[0].purl='javascript:alert(1)',
 d=>d.artifact_contexts[0].runtimes.push({...context.runtimes[0]}),
 d=>d.artifact_contexts[0].runtimes[0].approved=true,
]){const bad=structuredClone(declaration);mutate(bad);assert.throws(()=>buildReviewerRecord([envelope],{declaration:bad}));}
const old={...declaration,schema:'deepbom.review_declarations.v1'};delete old.artifact_contexts;
const legacy=buildReviewerRecord([envelope],{declaration:old});assert.equal(legacy.declarations.values.schema,'deepbom.review_declarations.v2');
assert.equal(reviewerDeliverables(legacy)['model-inventory.cdx.json'].dependencies,undefined,'missing declaration must not assert dependency absence');
const checked=attachReviewerFileChecks(record,[{filename:'model.tflite',sha256:envelope.identity.sha256,bytes:1}]);
assert.equal(checked.file_checks[0].status,'recorded_size_mismatch');
const scan=createDisclosureReview({maxNodes:10,maxString:50});scan.scan({sha256:'a'.repeat(64)},{notes:'/home/operator/model.onnx and user@hospital.internal '+'.'.repeat(100)},'/metadata');
const disclosure=scan.result();assert(disclosure.scan_limited);assert(disclosure.candidates.some(c=>c.category==='Local path'));assert(disclosure.candidates.every(c=>c.hash_scope==='scanned_prefix'));assert(!canonicalJson(disclosure).includes('/home/operator'));
// Bundle includes every source referenced by facts, including normalized annotations.
const zip=new Uint8Array(await(await reviewBundle(record,[envelope,session])).arrayBuffer());
const text=new TextDecoder().decode(zip);for(const s of record.sources)assert(text.includes('sources/'+s.sha256+'.json'));
for(const format of ['onnx','tflite','gguf','safetensors','coreml','executorch']){const posture=buildSecurityPostureEvidence({analysis:{format},model:{}});assert.equal(posture.execution_surface.format,format);assert.equal(posture.execution_integrity.conclusion,'not_assessed');}
console.log('Reviewer deliverables: declared bindings, official CycloneDX schema, non-inference, source preservation, digests, source closure, size contradictions and bounded disclosure passed.');

const prefix='/home/operator/'+ 'x'.repeat(8176);
assert.equal(prefix.length,8191);
const unicodeScan=createDisclosureReview();unicodeScan.scan({sha256:'a'.repeat(64)},prefix+'😀tail','/metadata/name');
const unicodeDisclosure=unicodeScan.result();assert(unicodeDisclosure.scan_limited);
assert.equal(unicodeDisclosure.candidates[0].value_sha256,sha256TextHex(prefix),'bounded scan must hash the exact complete-character prefix');
assert.equal(unicodeDisclosure.candidates[0].hash_scope,'scanned_prefix');
