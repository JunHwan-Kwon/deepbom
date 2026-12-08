import assert from 'node:assert/strict';
import {runBomInputProbes} from './bom-input-probes.mjs';
import {parseBomInput,applyBomInput,validateStandardBom} from '../web/lib/bom-input.js';
const {documents,inputs,envelope}=runBomInputProbes();let rejected=0;
function bad(run,pattern){assert.throws(run,pattern);rejected++;}
for(const {input,base} of inputs){
 bad(()=>applyBomInput(base,{...input,artifact_sha256:'0'.repeat(64)},envelope),/SHA-256 mismatch/);
 bad(()=>applyBomInput(base,{...input,artifact_set_sha256:'0'.repeat(64)},envelope),/artifact-set/);
 bad(()=>applyBomInput(base,{...input,subject:{name:'Overwrite observed filename'}},envelope),/conflicts/);
 bad(()=>applyBomInput(base,{...input,subject:{unknownField:true}},envelope),/official/);
 bad(()=>applyBomInput(base,{...input,document:{anything:{signature:{algorithm:'x'}}}},envelope),/sign the completed/);
 bad(()=>applyBomInput(base,{...input,document:{properties:[{name:'deepbom:spoof',value:'x'}]}},envelope),/reserved/);
 bad(()=>parseBomInput({...input,subject:{lossy:9007199254740992}}),/unsafe integer/);
 bad(()=>parseBomInput({...input,subject:{missing:undefined}}),/only JSON/);
}
bad(()=>parseBomInput('{"schema":1,"schema":2}'),/duplicate/i);
// Declaration input must not impersonate the artifact-observation compatibility
// properties, even if this artifact has no measured value for that property.
const cdx=inputs[0];
for(const name of ['mlbom:model:totalMacs','mlbom:model:quantizationClassification','mlbom:model:fullIntegerQuantized']){
 const property={name,value:'999999'};
 for(const patch of [
  {subject:{properties:[property]},document:{}},
  {subject:{modelCard:{properties:[property]}},document:{}},
  {subject:{},document:{properties:[property]}},
  {subject:{},document:{components:[{type:'library',name:'Declared helper',properties:[property]}]}}
 ])bad(()=>applyBomInput(cdx.base,{...cdx.input,...patch},envelope),/reserved/);
}
const legitimate=applyBomInput(cdx.base,{...cdx.input,subject:{properties:[
 {name:'publisher:review',value:'Declared review'},
 {name:'mlbom:future:publisherClaim',value:'Unverified declaration'}
]},document:{}},envelope);
assert(legitimate.metadata.component.properties.some(p=>p.name==='publisher:review'));
assert(legitimate.metadata.component.properties.some(p=>p.name==='mlbom:future:publisherClaim'));
bad(()=>applyBomInput(cdx.base,{...cdx.input,subject:{modelCard:{modelParameters:{inputs:[{format:'image'}]}}}},envelope),/read-only/);
const dangling=structuredClone(documents[0].document);dangling.metadata.component.modelCard.modelParameters.datasets=[{ref:'missing'}];bad(()=>validateStandardBom(dangling,'cyclonedx-1.7'),/unresolved/);
const duplicate=structuredClone(documents[0].document);duplicate.components.push(duplicate.components[0]);bad(()=>validateStandardBom(duplicate,'cyclonedx-1.7'),/duplicate|official/);
const v3=structuredClone(documents[2].document);delete v3['@graph'].find(r=>r.type==='dataset_DatasetPackage').builtTime;bad(()=>validateStandardBom(v3,'spdx-3.0.1'),/builtTime/);
const wrongTarget=structuredClone(documents[2].document);wrongTarget['@graph'].find(r=>r.relationshipType==='hasConcludedLicense').to=['https://example.invalid/dataset'];bad(()=>validateStandardBom(wrongTarget,'spdx-3.0.1'),/AnyLicenseInfo/);
const v2=structuredClone(documents[1].document);v2.packages[1].filesAnalyzed=true;bad(()=>validateStandardBom(v2,'spdx-2.3'),/verification code/);
const license=structuredClone(documents[1].document);license.packages[0].licenseConcluded='not a license';bad(()=>validateStandardBom(license,'spdx-2.3'),/license expression/);
const missingLicense=structuredClone(documents[1].document);missingLicense.packages[0].licenseConcluded='LicenseRef-missing';bad(()=>validateStandardBom(missingLicense,'spdx-2.3'),/license reference/);
const changed=structuredClone(inputs[2].input);changed.source.name='Different publisher record';const composed=applyBomInput(inputs[2].base,changed,envelope);assert.notEqual(composed['@graph'].find(r=>r.type==='SpdxDocument').spdxId,documents[2].document['@graph'].find(r=>r.type==='SpdxDocument').spdxId);
console.log(`BOM input: ${documents.length} standards round-trip native declarations with preserved source; ${rejected} negative checks passed.`);
