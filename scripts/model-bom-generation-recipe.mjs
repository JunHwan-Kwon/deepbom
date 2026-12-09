import assert from 'node:assert/strict';
import {standardBom as currentStandard,attachExtendedEvidence as currentExtended} from '../web/lib/bom-variants.js';

// These immutable catalogs were generated before variant document serials.
// Their recorded generator digests were checked against the original source.
const LEGACY = new Map([
  ['scripts/build-payload-checkpoint-boms.mjs','845fda2e87d8bd1aad22c12de09ac5123236b6c52760b4786ff560c654293947'],
  ['scripts/model-evidence-variants.mjs','19306bb1c41f534bd441b07df4bd54931a9c8c265d62a2da483f5a3b18466dd1'],
]);
const CURRENT='deepbom.standard_extended.native_identity.v2';
export function modelBomGenerationRecipe({path,sha256,recorded=null}) {
  let legacy=false;
  if(recorded){
    assert.equal(recorded.path,path,'Generator path changed');
    assert.match(recorded.sha256,/^[0-9a-f]{64}$/);
    if(Object.hasOwn(recorded,'recipe'))assert.equal(recorded.recipe,CURRENT,'Unsupported BOM generation recipe');
    else {assert.equal(recorded.sha256,LEGACY.get(path),'Unrecognized historical BOM generator');legacy=true;}
  }
  const finish=document=>{
    if(legacy&&document.bomFormat==='CycloneDX')delete document.serialNumber;
    return document;
  };
  return {
    generator:recorded?structuredClone(recorded):{path,sha256,recipe:CURRENT},
    standardBom:document=>finish(currentStandard(document)),
    attachExtendedEvidence:(document,payload)=>finish(currentExtended(document,payload)),
  };
}
