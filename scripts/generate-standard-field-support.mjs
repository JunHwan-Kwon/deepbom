import {runBomInputProbes} from './bom-input-probes.mjs';
import assert from 'node:assert/strict';
import {mkdirSync,readFileSync,writeFileSync,readdirSync} from 'node:fs';
import path from 'node:path';
import {versions,loadStandard,traceFields,digest} from './standard-field-inventory.mjs';
import {runFieldProbes,probeSource} from './standard-field-probes.mjs';
import {statuses,extractionLabels,declarationInputPolicies,ownerFiles,testFiles,assessField} from '../config/standard-field-support.mjs';
const target='web/guides/evidence-ir/standards';
const check=process.argv.includes('--check');
const outputs=new Map();
const emit=(name,value)=>outputs.set(name,typeof value==='string'?value:JSON.stringify(value)+'\n');
const report=runFieldProbes();
const imported=runBomInputProbes();
for(const {standard,input}of imported.inputs)emit(`examples/${standard}.input.json`,JSON.stringify(input,null,2)+'\n');
outputs.set('examples/observable.onnx',readFileSync('scripts/fixtures/artifact-metadata/observable.onnx'));
const sources={};
for(const source of new Set([...Object.values(ownerFiles).flat(),...Object.values(testFiles).flat(),probeSource,'scripts/standard-field-inventory.mjs','scripts/generate-standard-field-support.mjs','config/standard-field-support.mjs','config/spdx-23-field-sections.mjs','web/lib/artifact-evidence-envelope.js','web/lib/artifact-source-info.js','web/lib/bom-input.js','web/lib/bom-input-semantics.js','web/lib/spdx-document-identity.js','web/lib/bom-validators/spdx-identity-terms.js','scripts/generate-bom-validators.mjs','scripts/check-bom-input.mjs','scripts/bom-input-probes.mjs'])) {
  const bytes=readFileSync(source),url=`evidence/${source.replaceAll('/','__')}.txt`;
  sources[source]={url,sha256:digest(bytes)};emit(url,bytes.toString());
}
const manifest={schema:'deepbom.standard_field_support.v2',catalogVersion:'1.1.0',scope:'Current model artifact exporters: standalone audit and deployment contract pack. Automatic output cases are separate from artifact-bound native declaration input. Input capability does not assert per-field automatic extraction or universal conformance.',statuses,extractionLabels,declarationInputPolicies,versions:[],verification:'verification.json',sources};
const verification={declarationCases:imported.documents.map(({id,version})=>({id,version,result:'passed',mode:'native-declaration-input',input:`examples/${version}.input.json`,inputSha256:digest(outputs.get(`examples/${version}.input.json`)),checks:['official-schema','reference-and-cardinality-checks','complete-input-and-source-preservation','original-export-not-mutated']})),schema:'deepbom.standard_field_verification.v1',method:'Executed fixtures + pinned official schemas + explicit identity/envelope/AI boundary assertions. Field presence is traced only after document validation. This is evidence for the named cases, not every legal value or universal standards conformance.',cases:report.cases,inputs:report.inputs,negativeChecks:report.negativeChecks,sourceDigests:Object.fromEntries(Object.entries(sources).map(([p,s])=>[p,s.sha256]))};
for(const version of versions) {
  const standard=loadStandard(version);
  const observations=new Map();
  for(const probe of report.documents.filter(p=>p.version===version.id)) {
    for(const [id,paths] of traceFields(standard,probe.document)) {
      assert(standard.fields.some(f=>f.id===id),`Emitted field not in inventory: ${id}`);
      if(!observations.has(id))observations.set(id,[]);
      observations.get(id).push({case:probe.id,paths:[...paths].sort()});
    }
  }
  const fields=standard.fields.map(field=>{
    const observed=observations.get(field.id)||[];
    const assessment=assessField(field,version.id,observed);
    if(assessment.status==='extension') {
      const probe=report.documents.find(p=>p.id===assessment.preservationCase);assert(probe,assessment.preservationCase);
      const envelope=version.id==='spdx-2.3'?JSON.parse(probe.document.annotations[0].comment).evidence_envelope:JSON.parse(probe.document['@graph'].find(n=>n.type==='Annotation').statement).evidence_envelope;
      assert.equal(envelope.metadata.producer_name,'audit_producer');assert.equal(envelope.metadata.producer_version,'1.2.3');
    }
    return {...field,...assessment,observations:observed};
  });
  const counts=Object.fromEntries(Object.keys(statuses).map(key=>[key,fields.filter(f=>f.status===key).length]));
  const chunks=[];
  for(let i=0;i<fields.length;i+=200) {
    const name=`catalog/${version.id}-${i/200+1}.json`,json=JSON.stringify(fields.slice(i,i+200))+'\n';
    emit(name,json);chunks.push({url:name,sha256:digest(json),fields:Math.min(200,fields.length-i)});
  }
  manifest.versions.push({id:version.id,standard:version.standard,version:version.version,specification:version.specification,fieldCount:fields.length,declarationCount:standard.declarations.length,requiredCount:fields.filter(f=>f.required).length,normativeOverrides:fields.filter(f=>f.normativeOverride).length,counts,chunks,sources:standard.sources,owners:ownerFiles[version.id],tests:testFiles[version.id],cases:report.cases.filter(c=>c.version===version.id).map(c=>c.id)});
}
emit('verification.json',verification);manifest.verificationSha256=digest(outputs.get('verification.json'));emit('support.json',manifest);
for(const [relative,content] of outputs) {
  const file=path.join(target,relative);
  if(check)assert.deepEqual(readFileSync(file,Buffer.isBuffer(content)?undefined:'utf8'),content,`Generated standards data stale: ${file}`);
  else {mkdirSync(path.dirname(file),{recursive:true});writeFileSync(file,content);}
}
for(const folder of ['catalog','evidence','examples'])for(const file of readdirSync(`${target}/${folder}`))assert(outputs.has(`${folder}/${file}`),`Stale generated artifact: ${folder}/${file}`);
console.log(JSON.stringify({status:check?'current':'generated',versions:manifest.versions.map(v=>({id:v.id,fields:v.fieldCount,declarations:v.declarationCount,counts:v.counts,normativeOverrides:v.normativeOverrides})),cases:report.cases.length,bytes:[...outputs.values()].reduce((n,s)=>n+Buffer.byteLength(s),0)}));
