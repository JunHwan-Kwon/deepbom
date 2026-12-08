// Reproducible examples are executed, schema-validated and semantically asserted before publication.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {parseMetadataModel} from '../web/lib/metadata-model-adapters.js';
import {analyzeOnnxModel} from '../web/onnx.js';
import {buildArtifactEvidenceEnvelope} from '../web/lib/artifact-evidence-envelope.js';
import {buildPublicCycloneDx17ArtifactContract} from '../web/lib/public-cyclonedx-export.js';
import {buildDeploymentContractDocuments,buildCycloneDxEvidenceDocument} from '../web/lib/report-export-contracts.js';
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex,sha256BytesHex} from '../web/lib/sha256-sync.js';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
import {assertSpdx30} from './spdx-30-schema.mjs';
import {digest} from './standard-field-inventory.mjs';
const generatedAt='2026-12-07T00:00:00Z';
export const probeSource='scripts/standard-field-probes.mjs';
export function runFieldProbes() {
  const documents=[],cases=[],inputs=[];
  const add=(version,id,document,description,mode='artifact')=>{
    ({'cyclonedx-1.7':assertCycloneDx17,'spdx-2.3':assertSpdx23,'spdx-3.0.1':assertSpdx30})[version](document);
    documents.push({version,id,document});
    cases.push({id,version,description,mode,result:'passed',checks:['official-schema','field-presence-at-recorded-path','identity-and-evidence-assertions']});
  };
  for(const [filename,format] of [['observable.safetensors','safetensors'],['observable.onnx','onnx'],['observable.gguf','gguf'],['declared-architecture.gguf','gguf']]) {
    const source=`scripts/fixtures/artifact-metadata/${filename}`,bytes=new Uint8Array(readFileSync(source));inputs.push({path:source,sha256:digest(bytes)});
    const analysis=format==='onnx'?analyzeOnnxModel(bytes,filename):parseMetadataModel(bytes,filename,bytes.length,format);
    const options={generatedAt,hash:sha256BytesHex(bytes),fileSizeBytes:bytes.length};
    const envelope=buildArtifactEvidenceEnvelope(analysis,options);
    const casePrefix=filename==='declared-architecture.gguf'?'gguf-declared-architecture':format;
    const cdx=buildPublicCycloneDx17ArtifactContract(analysis,options);
    if(filename==='declared-architecture.gguf'){assert.equal(cdx.metadata.component.modelCard.modelParameters.modelArchitecture,'llama');assert.equal(cdx.metadata.component.externalReferences.length,3);}
    const attachment=cdx.declarations.evidence[0].data[0].contents.attachment;
    assert.equal(cdx.metadata.component.hashes[0].content,options.hash);
    assert.equal(attachment.encoding,'base64');
    assert.deepEqual(JSON.parse(Buffer.from(attachment.content,'base64').toString()).metadata,envelope.metadata);
    add('cyclonedx-1.7',`${casePrefix}-artifact-cdx`,cdx,`${filename}: parsed artifact; hash and preserved metadata asserted.`);
    const pack=buildDeploymentContractDocuments(analysis,options);
    for(const [role,document] of Object.entries(pack.documents)) if(document?.bomFormat==='CycloneDX') {
      assert.equal(document.specVersion,'1.7');
      add('cyclonedx-1.7',`${casePrefix}-${role}-cdx`,document,`${filename}: deployment contract pack / ${role}; official schema and emitted field paths checked.`,`contract-pack/${role}`);
    }
    for(const version of ['2.3','3.0.1']) {
      const doc=buildSpdxArtifactDocument(envelope,{generatedAt,version});
      const embedded=version==='2.3'?JSON.parse(doc.annotations[0].comment).evidence_envelope:JSON.parse(doc['@graph'].find(n=>n.type==='Annotation').statement).evidence_envelope;
      assert.deepEqual(embedded,envelope);
      if(format==='gguf'){const info=version==='2.3'?doc.packages[0].sourceInfo:doc['@graph'].find(n=>n.type==='software_Package').software_sourceInfo;assert(!info.includes('producer_name'));assert(info.includes(filename==='observable.gguf'?'general.author':'general.source.url'));}
      if(version==='2.3')assert.equal(doc.packages[0].checksums[0].checksumValue,options.hash);
      else assert.equal(doc['@graph'].find(n=>n.type==='software_Package').verifiedUsing[0].hashValue,options.hash);
      add(`spdx-${version}`,`${casePrefix}-artifact-spdx-${version}`,doc,`${filename}: parsed artifact; complete envelope and SHA-256 equality asserted.`);
    }
    if(format!=='onnx')continue;
    for(const [label,license] of [['custom','Custom fixture license declaration'],['unknown',null]]) {
      const changed=structuredClone(envelope);changed.metadata.license=license;
      // Explicit test inputs, not claims that external files or supplier facts were extracted from this ONNX file.
      changed.external_files=[{path:'fixture-external.bin',sha256:sha256BytesHex(new Uint8Array([1,2,3,4])),byte_length:4}];
      delete changed.envelope_sha256;changed.envelope_sha256=sha256TextHex(canonicalJson(changed));
      if(label==='custom') {
        const cdxDeclared=buildCycloneDxEvidenceDocument(analysis,{...options,artifactEvidenceEnvelope:changed,author:{name:'Fixture document author',email:'fixture@example.invalid'}});
        assert.equal(cdxDeclared.metadata.authors[0].email,'fixture@example.invalid');
        assert.equal(cdxDeclared.components[0].hashes[0].content,changed.external_files[0].sha256);
        assert.equal(cdxDeclared.components[0].scope,'optional');
        add('cyclonedx-1.7','declared-external-author-cdx',cdxDeclared,'Synthetic external-file evidence and explicitly supplied document-author email; file SHA-256, scope and author email asserted.','explicit-builder-declaration');
      }
      const v2=buildSpdxArtifactDocument(changed,{generatedAt});
      assert(v2.relationships.some(r=>r.relationshipType==='DEPENDS_ON'));
      if(license)assert.equal(v2.hasExtractedLicensingInfos[0].extractedText,license);
      else assert.equal(v2.packages[0].licenseDeclared,'NOASSERTION');
      add('spdx-2.3',`declared-${label}-spdx-2.3`,v2,'Synthetic license/external-file fixture; relationship and declared text or explicit unknown asserted.','synthetic');
      for(const type of ['Organization','Person','SoftwareAgent']) {
        const aiPackageDeclaration={source:'Explicit test declaration (not extracted)',releaseTime:'2026-01-02T00:00:00Z',packageVersion:'1.0',downloadLocation:'https://example.invalid/model',suppliedBy:{type,name:'Fixture producer'}};
        const v3=buildSpdxArtifactDocument(changed,{generatedAt,version:'3.0.1',aiPackageDeclaration});
        const model=v3['@graph'].find(n=>n.type==='ai_AIPackage');
        assert.equal(model.releaseTime,aiPackageDeclaration.releaseTime);assert.equal(model.software_packageVersion,'1.0');
        assert(JSON.parse(model.ai_informationAboutTraining).training_info.length>0);
        if(license)assert(v3['@graph'].some(n=>n.simplelicensing_licenseText===license));
        add('spdx-3.0.1',`declared-${label}-${type}-spdx-3.0.1`,v3,`Synthetic AI release/supplier (${type})/license declaration; required fields and serialized ONNX training information asserted.`,'explicit-builder-declaration');
      }
    }
  }
  const ai=documents.find(d=>d.id==='declared-custom-Organization-spdx-3.0.1').document;
  const missing=structuredClone(ai);delete missing['@graph'].find(n=>n.type==='ai_AIPackage').releaseTime;
  assert.throws(()=>assertSpdx30(missing),/Required AI field/);
  const badLicense=structuredClone(ai),text=badLicense['@graph'].find(n=>n.type==='simplelicensing_SimpleLicensingText');
  badLicense['@graph'].find(n=>n.relationshipType==='hasDeclaredLicense').to=[text.spdxId];
  assert.throws(()=>assertSpdx30(badLicense),/AnyLicenseInfo/);
  return {documents,cases,inputs,negativeChecks:['AI missing releaseTime rejected','SimpleLicensingText rejected as AnyLicenseInfo relationship target']};
}
