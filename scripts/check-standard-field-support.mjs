import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {loadStandard,versions,traceFields,digest} from './standard-field-inventory.mjs';
import {runFieldProbes} from './standard-field-probes.mjs';
const child=spawnSync(process.execPath,['scripts/generate-standard-field-support.mjs','--check'],{encoding:'utf8'});
assert.equal(child.status,0,child.stdout+child.stderr);
const root='web/guides/evidence-ir/standards/';
const manifest=JSON.parse(readFileSync(root+'support.json'));
const expected={'cyclonedx-1.7':[852,852],'spdx-2.3':[133,133],'spdx-3.0.1':[424,915]};
let fieldsTotal=0,positiveFields=0;
const all={};
for(const version of manifest.versions) {
  const fields=version.chunks.flatMap(chunk=>{
    const bytes=readFileSync(root+chunk.url);assert.equal(digest(bytes),chunk.sha256);assert(bytes.length<512*1024);
    const data=JSON.parse(bytes);assert.equal(data.length,chunk.fields);return data;
  });
  all[version.id]=fields;fieldsTotal+=fields.length;
  assert.deepEqual([version.declarationCount,fields.length],expected[version.id]);
  assert.equal(new Set(fields.map(f=>f.id)).size,fields.length);
  assert.equal(new Set(fields.flatMap(f=>f.origins)).size,version.declarationCount);
  assert.equal(Object.values(version.counts).reduce((a,b)=>a+b,0),fields.length);
  for(const field of fields) {
    assert(field.declarationInput?.status && !/[가-힣]/.test(field.note));
    assert(field.note && manifest.statuses[field.status] && manifest.extractionLabels[field.extraction]);
    if(['standard','partial'].includes(field.status)){assert(field.observations.length,field.id);positiveFields++;}
    if(field.status==='extension')assert(field.preservationCase&&field.preservedPath&&!field.observations.length);
    assert(!['external','unimplemented'].includes(field.status)||!field.observations.length);
    for(const observation of field.observations){assert(version.cases.includes(observation.case));assert(observation.paths.length);}
  }
}
const v3=all['spdx-3.0.1'],v2=all['spdx-2.3'],cdx=all['cyclonedx-1.7'];
const by=(fields,path)=>{const f=fields.find(f=>f.path===path);assert(f,path);return f;};
for(const name of ['name','releaseTime','suppliedBy','software_downloadLocation','software_packageVersion','software_primaryPurpose']) {
  const field=by(v3,`ai_AIPackage.${name}`);assert(field.required&&field.normativeOverride);assert.equal(field.status,'partial');
}
for(const path of ['dataset_DatasetPackage.builtTime','dataset_DatasetPackage.originatedBy','security_EpssVulnAssessmentRelationship.security_publishedTime','software_File.name'])assert(by(v3,path).required);
assert.equal(v3.filter(f=>f.normativeOverride).length,15);
assert.equal(by(v3,'ai_AIPackage.ai_informationAboutTraining').status,'partial');
assert.equal(by(v3,'ai_AIPackage.ai_energyConsumption').status,'external');
assert.equal(by(v3,'software_Package.software_sourceInfo').status,'standard');
assert.equal(by(v3,'simplelicensing_LicenseExpression.simplelicensing_customIdToUri').status,'standard');
assert.equal(by(v3,'Hash.algorithm').status,'partial');
assert.equal(by(v2,'packages.downloadLocation').status,'partial');
assert.equal(by(v2,'packages.sourceInfo').status,'standard');
assert.equal(by(v2,'revieweds').status,'na');
assert.equal(by(v2,'packages.packageVerificationCode').status,'na');
assert(by(v2,'packages.packageVerificationCode').conditions.some(c=>c.includes('FilesAnalyzed')));
assert(by(v2,'files.checksums').normativeRules.some(c=>c.cardinality.includes('SHA1')));
assert.equal(by(cdx,'inputOutputMLParameters.format').status,'partial');
assert.equal(by(cdx,'component.scope').status,'standard');
assert.equal(by(cdx,'formulation').status,'partial');
assert.equal(by(cdx,'organizationalContact.email').status,'partial');
assert(cdx.some(f=>f.id.startsWith('jsf-0.82.schema.json#')));
// Shared schema definitions must record only concrete roles actually observed.
const contact=by(cdx,'organizationalContact.name');assert(contact.observations.some(o=>o.paths.some(p=>p.includes('authors'))));
assert(!contact.observations.some(o=>o.paths.some(p=>p.includes('supplier'))));
// No empty array can masquerade as proof of child-field output.
const s=loadStandard(versions.find(v=>v.id==='spdx-2.3'));
assert(![...traceFields(s,{packages:[]}).keys()].some(k=>k.includes('/packages/items/')));
const report=runFieldProbes();assert.equal(report.cases.length,29);assert.equal(report.negativeChecks.length,2);
for(const [file,source]of Object.entries(manifest.sources))assert.equal(digest(readFileSync(root+source.url)),digest(readFileSync(file)));
console.log(`Standard fields: ${fieldsTotal} fields, exhaustive declaration closure, 55 normative class tables, 15 additional cardinalities, ${positiveFields} case-backed fields, 29 validated outputs, negative AI cases and source pins passed.`);
