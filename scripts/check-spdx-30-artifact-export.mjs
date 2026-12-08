import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {parseMetadataModel} from '../web/lib/metadata-model-adapters.js';
import {buildArtifactEvidenceEnvelope} from '../web/lib/artifact-evidence-envelope.js';
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {isSpdxLicenseExpression} from '../web/lib/spdx-license-declaration.js';
import {sha256BytesHex,sha256TextHex} from '../web/lib/sha256-sync.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {assertSpdx30} from './spdx-30-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
const bytes=new Uint8Array(await fs.readFile('scripts/fixtures/artifact-metadata/observable.safetensors'));
const analysis=parseMetadataModel(bytes,'observable.safetensors',bytes.length,'safetensors');
const base=buildArtifactEvidenceEnvelope(analysis,{hash:sha256BytesHex(bytes)});
const opts={version:'3.0.1',generatedAt:'2026-12-07T00:00:00Z'};
const doc=buildSpdxArtifactDocument(base,opts);assertSpdx30(doc);
assert.deepEqual(doc,buildSpdxArtifactDocument(base,opts));
assert.equal(doc['@graph'].find(r=>r.type==='software_Package').releaseTime,undefined);
assert(doc['@graph'].some(r=>r.simplelicensing_licenseExpression==='MIT'));
assert(!doc['@graph'].some(r=>r.type==='ai_AIPackage'));
assert.throws(()=>buildSpdxArtifactDocument(base,{...opts,version:'3.0'}),/Unsupported SPDX version/);
assert.throws(()=>buildSpdxArtifactDocument(base,{...opts,aiPackageDeclaration:{}}),/requires a source/);
const aiPackageDeclaration={source:'Selected producer declaration',releaseTime:'2026-01-02T00:00:00Z',packageVersion:'1.0',suppliedBy:{type:'Organization',name:'Fixture producer'},downloadLocation:'https://example.invalid/model'};
const ai=buildSpdxArtifactDocument(base,{...opts,aiPackageDeclaration});assertSpdx30(ai);
assert(ai['@graph'].some(r=>r.type==='ai_AIPackage'));
assert.throws(()=>buildSpdxArtifactDocument(base,{...opts,aiPackageDeclaration:{...aiPackageDeclaration,releaseTime:'2026-02-30T00:00:00Z'}}),/valid releaseTime/);
const missing=structuredClone(ai);delete missing['@graph'].find(r=>r.type==='ai_AIPackage').releaseTime;
assert.throws(()=>assertSpdx30(missing),/Required AI field/,'Normative AI requirement must be checked even if official JSON Schema omits it');
const tampered=structuredClone(base);tampered.metadata.license='GPL-3.0-only';assert.throws(()=>buildSpdxArtifactDocument(tampered,opts),/valid evidence envelope/);
for(const value of ['MIT','MIT OR Apache-2.0','(MIT AND BSD-3-Clause) OR Apache-2.0','GPL-2.0-only WITH Classpath-exception-2.0'])assert(isSpdxLicenseExpression(value),value);
for(const value of ['invented-license','MIT AND','MIT WITH invented-exception','MIT Apache-2.0','LicenseRef-Unknown','MIT) OR (Apache-2.0'])assert(!isSpdxLicenseExpression(value),value);
for(const license of ['Custom noncommercial declaration','  MIT  ','NONE',null]) {
 const envelope=structuredClone(base);envelope.metadata.license=license;delete envelope.envelope_sha256;envelope.envelope_sha256=sha256TextHex(canonicalJson(envelope));
 const a=buildSpdxArtifactDocument(envelope,{...opts,version:'2.3'}),b=buildSpdxArtifactDocument(envelope,opts);assertSpdx23(a);assertSpdx30(b);
 assert.equal(JSON.parse(a.annotations[0].comment).evidence_envelope.metadata.license,license);
 if(license?.startsWith('Custom')) {assert.equal(a.hasExtractedLicensingInfos[0].extractedText,license);assert(b['@graph'].some(r=>r.simplelicensing_licenseText===license));}
}
const customEnvelope=structuredClone(base);customEnvelope.metadata.license='Custom source license declaration';customEnvelope.external_files=[{path:'weights.bin',sha256:'b'.repeat(64),byte_length:16}];delete customEnvelope.envelope_sha256;customEnvelope.envelope_sha256=sha256TextHex(canonicalJson(customEnvelope));
const customAi=buildSpdxArtifactDocument(customEnvelope,{...opts,aiPackageDeclaration});assertSpdx30(customAi);
const customExpression=customAi['@graph'].find(row=>row.simplelicensing_licenseExpression?.startsWith('LicenseRef-'));
assert.equal(customExpression.simplelicensing_customIdToUri.length,1);
const invalidLicenseTarget=structuredClone(customAi);invalidLicenseTarget['@graph'].find(row=>row.relationshipType==='hasDeclaredLicense').to=[customExpression.simplelicensing_customIdToUri[0].value];assert.throws(()=>assertSpdx30(invalidLicenseTarget),/AnyLicenseInfo/);
if(process.env.DEEPBOM_SPDX_TEST_OUTPUT_DIR) {
 const path=process.env.DEEPBOM_SPDX_TEST_OUTPUT_DIR;await fs.mkdir(path,{recursive:true});
 await fs.writeFile(`${path}/custom-ai.spdx.json`,JSON.stringify(customAi,null,2));
 await fs.writeFile(`${path}/software.spdx.json`,JSON.stringify(doc,null,2));await fs.writeFile(`${path}/ai.spdx.json`,JSON.stringify(ai,null,2));
}
console.log('SPDX 2.3 / 3.0.1: official schema pins, deterministic JSON-LD, full envelope, license expressions/text, unknown fields, conditional AI profile, negative cardinalities and tamper rejection passed.');
