import {buildSingleFileArtifactSet} from '../web/lib/artifact-set.js';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {analyzeOnnxModel} from '../web/onnx.js';
import {buildArtifactEvidenceEnvelope} from '../web/lib/artifact-evidence-envelope.js';
import {buildPublicCycloneDx17ArtifactContract} from '../web/lib/public-cyclonedx-export.js';
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {bomInputTemplate,bindBomInput,applyBomInput,validateStandardBom} from '../web/lib/bom-input.js';
import {sha256BytesHex} from '../web/lib/sha256-sync.js';
export function runBomInputProbes(){
 const bytes=new Uint8Array(readFileSync('scripts/fixtures/artifact-metadata/observable.onnx'));
 const analysis=analyzeOnnxModel(bytes,'observable.onnx'),options={hash:sha256BytesHex(bytes),fileSizeBytes:bytes.length,generatedAt:'2026-12-07T00:00:00Z'};
 analysis.artifact_set=buildSingleFileArtifactSet({filename:'observable.onnx',format:'onnx',sha256:options.hash,byteLength:bytes.length});
 const envelope=buildArtifactEvidenceEnvelope(analysis,options),documents=[],inputs=[];
 for(const standard of ['cyclonedx-1.7','spdx-2.3','spdx-3.0.1']){
  const input=bomInputTemplate(envelope,standard);input.source={name:'Fixture publisher declaration',uri:'https://example.invalid/declaration'};
  if(standard==='cyclonedx-1.7'){
   input.subject={supplier:{name:'Fixture supplier',url:['https://example.invalid']},modelCard:{modelParameters:{task:'classification',datasets:[{ref:'fixture-data'}]},considerations:{technicalLimitations:['Fixture declaration only']}}};
   input.document={components:[{type:'data','bom-ref':'fixture-data',name:'Declared dataset',data:[{type:'dataset',name:'Fixture data',contents:{url:'https://example.invalid/data'}}]}],dependencies:[{ref:'urn:deepbom:subject',dependsOn:['fixture-data']}]};
  }else if(standard==='spdx-2.3'){
   input.subject={supplier:'Organization: Fixture supplier',downloadLocation:'https://example.invalid/model',licenseConcluded:'MIT',copyrightText:'Copyright fixture'};
   input.document={packages:[{SPDXID:'SPDXRef-DeclaredData',name:'Declared dataset',downloadLocation:'https://example.invalid/data',filesAnalyzed:false,licenseConcluded:'NOASSERTION',licenseDeclared:'CC0-1.0',copyrightText:'NOASSERTION'}],relationships:[{spdxElementId:'urn:deepbom:subject',relationshipType:'OTHER',relatedSpdxElement:'SPDXRef-DeclaredData',comment:'Publisher-declared training dataset; unverified'}]};
  }else{
   input.ai_package={source:input.source.name,releaseTime:'2026-01-02T00:00:00Z',packageVersion:envelope.metadata.model_version||'1.0',downloadLocation:'https://example.invalid/model',suppliedBy:{type:'Organization',name:'Fixture supplier'}};
   input.subject={ai_autonomyType:'no',ai_useSensitivePersonalInformation:'no',ai_limitation:'Publisher-declared limitation'};
   input.document={'@graph':[
    {type:'Organization',spdxId:'https://example.invalid/data-producer',creationInfo:'urn:deepbom:creation-info',name:'Declared dataset producer'},
    {type:'dataset_DatasetPackage',spdxId:'https://example.invalid/dataset',creationInfo:'urn:deepbom:creation-info',name:'Declared dataset',software_primaryPurpose:'data',dataset_datasetType:['structured'],builtTime:'2026-01-01T00:00:00Z',releaseTime:'2026-01-02T00:00:00Z',originatedBy:['https://example.invalid/data-producer'],software_downloadLocation:'https://example.invalid/data'},
    {type:'Relationship',spdxId:'https://example.invalid/trained-on',creationInfo:'urn:deepbom:creation-info',from:'urn:deepbom:subject',to:['https://example.invalid/dataset'],relationshipType:'trainedOn',completeness:'noAssertion'},
    {type:'simplelicensing_LicenseExpression',spdxId:'https://example.invalid/license',creationInfo:'urn:deepbom:creation-info',simplelicensing_licenseExpression:'MIT'},
    {type:'Relationship',spdxId:'https://example.invalid/concluded-license',creationInfo:'urn:deepbom:creation-info',from:'urn:deepbom:subject',to:['https://example.invalid/license'],relationshipType:'hasConcludedLicense',completeness:'noAssertion'}]};
  }
  bindBomInput(input,envelope,standard);
  const base=standard==='cyclonedx-1.7'?buildPublicCycloneDx17ArtifactContract(analysis,options):buildSpdxArtifactDocument(envelope,{version:standard.slice(5),generatedAt:options.generatedAt,aiPackageDeclaration:input.ai_package});
  const original=JSON.stringify(base),document=applyBomInput(base,input,envelope);assert.equal(JSON.stringify(base),original,'Do not mutate baseline evidence');
  const receipt=standard==='cyclonedx-1.7'?JSON.parse(document.properties.find(p=>p.name==='deepbom:bomInput').value):standard==='spdx-2.3'?JSON.parse(document.annotations.at(-1).comment):JSON.parse(document['@graph'].find(n=>n.type==='Annotation'&&n.statement.includes('deepbom.bom_input_receipt.v1')).statement);
  assert.deepEqual(receipt.input,input);assert.equal(receipt.evidence_class,'DECLARED_UNVERIFIED');assert(receipt.imported_paths.length);
  validateStandardBom(document,standard);documents.push({id:`import-${standard}`,version:standard,document});inputs.push({standard,input,base});
 }
 return {documents,inputs,envelope};
}
