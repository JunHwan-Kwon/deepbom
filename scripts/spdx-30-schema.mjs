import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import Ajv2020 from 'ajv/dist/2020.js';
const root=new URL('../reference/spdx/3.0.1/',import.meta.url);
const lock=JSON.parse(readFileSync(new URL('schema-lock.json',root)));
for(const [file,pin] of Object.entries(lock.files)) assert.equal(createHash('sha256').update(readFileSync(new URL(file,root))).digest('hex'),pin.sha256,`SPDX 3.0.1 pin mismatch: ${file}`);
const validate=new Ajv2020({strict:false,allErrors:true}).compile(JSON.parse(readFileSync(new URL('spdx-json-schema.json',root))));
export function assertSpdx30(document) {
  assert(validate(document), JSON.stringify(validate.errors)?.slice(0,8000));
  const graph=document['@graph'], byId=new Map(graph.map(row=>[row.spdxId || row['@id'],row]));
  assert.equal(byId.size,graph.length,'SPDX identities must be unique');
  const docs=graph.filter(row=>row.type==='SpdxDocument'); assert.equal(docs.length,1);
  for(const id of [...docs[0].rootElement,...docs[0].element]) assert(byId.has(id),'Unresolved collection member');
  for(const row of graph) {
    if (row.creationInfo) assert.equal(byId.get(row.creationInfo)?.type,'CreationInfo');
    if(row.type==='CreationInfo') {assert.equal(row.specVersion,'3.0.1');for(const id of row.createdBy)assert(['Agent','SoftwareAgent','Organization','Person'].includes(byId.get(id)?.type));}
    if(row.type==='Relationship') for(const id of [row.from,...row.to]) assert(byId.has(id) || /^https:\/\/spdx.org\/rdf\/3.0.1\/terms\/ExpandedLicensing\/(NoAssertion|None)License$/.test(id),'Unresolved relationship');
    if(row.type==='Annotation') assert(byId.has(row.subject));
    if(row.type==='Relationship' && ['hasDeclaredLicense','hasConcludedLicense'].includes(row.relationshipType)) {
      assert.equal(row.to.length,1);
      for(const id of row.to) assert(byId.get(id)?.type==='simplelicensing_LicenseExpression' || /^https:\/\/spdx.org\/rdf\/3.0.1\/terms\/ExpandedLicensing\/(NoAssertion|None)License$/.test(id),'License relationships require AnyLicenseInfo, not bare SimpleLicensingText');
    }
    if(row.type==='simplelicensing_LicenseExpression') for(const mapping of row.simplelicensing_customIdToUri || []) {
      assert.equal(byId.get(mapping.value)?.type,'simplelicensing_SimpleLicensingText');
      assert.equal(row.simplelicensing_licenseExpression,mapping.key);
    }
    if(row.type==='ai_AIPackage') {
      for(const field of ['name','releaseTime','suppliedBy','software_downloadLocation','software_packageVersion','software_primaryPurpose']) assert(row[field],`Required AI field missing: ${field}`);
      assert(byId.has(row.suppliedBy));
      for(const type of ['hasDeclaredLicense','hasConcludedLicense'])assert.equal(graph.filter(r=>r.type==='Relationship'&&r.from===row.spdxId&&r.relationshipType===type).length,1);
    }
  }
}
