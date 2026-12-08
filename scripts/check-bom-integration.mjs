import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {spawnSync} from 'node:child_process';
import {mergeModelBom,parseIntegrationBom,integrationFiles} from '../web/lib/bom-integration.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
const dir='.local-validation/bom-integration-20261207';await mkdir(dir,{recursive:true});
const modelPath=dir+'/tested-model.cdx.json';
const run=spawnSync(process.execPath,['bin/deepbom.mjs','audit','web/samples/gpu_partition_probe.onnx','--output-format','cyclonedx','--timestamp','2026-12-07T00:00:00Z','-o',modelPath],{encoding:'utf8'});
assert.equal(run.status,0,run.stderr);
const model=JSON.parse(await readFile(modelPath,'utf8'));
const baseFor=v=>({bomFormat:'CycloneDX',specVersion:v,version:3,serialNumber:'urn:uuid:12345678-1234-4234-8234-123456789012',metadata:{timestamp:'2025-01-01T00:00:00Z',component:{type:'application',name:'existing-product','bom-ref':'product',version:'1.0.0'},tools:[{vendor:'Example',name:'Original tool',version:'1'}]},components:[{type:'library',name:'existing-library','bom-ref':model.metadata.component['bom-ref'],version:'2',licenses:[{license:{id:'MIT'}}],properties:[{name:'original:fact',value:'keep exactly'}]}],dependencies:[{ref:'product',dependsOn:[model.metadata.component['bom-ref']]}],properties:[{name:'original:document',value:'retained'}]});
const options={generatedAt:'2026-12-07T01:02:03Z'};
let passed=0;
for(const version of ['1.4','1.5','1.6','1.7']){
 const base=baseFor(version);if(version==='1.4')delete base.properties;const snapshot=structuredClone(base);
 const merged=await mergeModelBom(base,model,options),doc=merged.document,added=doc.components[1];
 assert.deepEqual(base,snapshot,'caller base is immutable');
 assert.equal(doc.specVersion,'1.7');assert.deepEqual(doc.metadata.component,base.metadata.component);
 assert.deepEqual(doc.components[0],base.components[0]);assert.deepEqual(doc.dependencies.slice(0,base.dependencies.length),base.dependencies);
 assert.notEqual(added['bom-ref'],base.components[0]['bom-ref'],'collisions must be namespaced');
 assert.deepEqual(added.hashes,model.metadata.component.hashes);
 assert.deepEqual(JSON.parse(added.properties.find(p=>p.name==='deepbom:integration:sourceBom').value),model,'complete source document survives');
 assert.equal(merged.receipt.model_canonical_sha256,sha256TextHex(canonicalJson(model)));
 assert.equal(merged.receipt.base_canonical_sha256,sha256TextHex(canonicalJson(base)));
 assert.deepEqual(merged.receipt.original_base_metadata.tools,base.metadata.tools);
 assert.deepEqual(await mergeModelBom(base,model,options),merged,'fixed inputs/time are deterministic');
 assert.deepEqual(doc.declarations.evidence.map(r=>r.data),model.declarations.evidence.map(r=>r.data),'inline envelope bytes survive unchanged');
 const dependency=await mergeModelBom(base,model,{...options,relationship:'dependency'});
 assert.deepEqual(dependency.document.dependencies.find(d=>d.ref==='product').dependsOn,[model.metadata.component['bom-ref'],dependency.receipt.model_bom_ref]);
 assert.equal(merged.receipt.relationship,'inventory');
 const files=integrationFiles(merged);assert.deepEqual(JSON.parse(files['model-original.cdx.json']),model);
 await writeFile(dir+'/input-'+version+'.cdx.json',JSON.stringify(base,null,2));
 await writeFile(dir+'/merged-'+version+'.cdx.json',files['product.cdx.json']);
 passed++;
}
const related=structuredClone(model),ref=related.metadata.component['bom-ref'];
related.metadata.component.description=ref;
related.vulnerabilities=[{id:'CVE-2026-0001',affects:[{ref}]}];
related.annotations=[{'bom-ref':'annotation',subjects:[ref],annotator:{individual:{name:'Reviewer'}},timestamp:'2026-12-07T00:00:00Z',text:'Source claim, not a finding established by this merge'}];
const relatedMerged=await mergeModelBom(baseFor('1.7'),related,options);
assert.equal(relatedMerged.document.vulnerabilities[0].affects[0].ref,relatedMerged.receipt.model_bom_ref);
assert.equal(relatedMerged.document.annotations[0].subjects[0],relatedMerged.receipt.model_bom_ref);
assert.equal(relatedMerged.document.components[1].description,ref,'ordinary strings must not be rewritten as references');passed++;
const bad=[
 ['unsupported version',b=>b.specVersion='2.0',/1\.4.*1\.7/],
 ['unknown field',b=>b.unknown=true,/official/],
 ['duplicate reference',b=>b.components.push(structuredClone(b.components[0])),/duplicate/],
 ['dangling reference',b=>b.dependencies[0].dependsOn.push('missing'),/unresolved/],
 ['signed input',b=>b.signature={algorithm:'HS256',value:'YWJj'},/signed/],
 ['unsafe integer',b=>b.version=Number.MAX_SAFE_INTEGER+1,/unsafe/],
 ['reserved key',b=>b.properties[0]=JSON.parse('{"__proto__":{}}'),/reserved/],
];
for(const [label,mutate,pattern]of bad){const b=baseFor('1.7');mutate(b);await assert.rejects(mergeModelBom(b,model,options),pattern,label);passed++;}
await assert.rejects(parseIntegrationBom('{"bomFormat":"CycloneDX","bomFormat":"CycloneDX"}'),/duplicate/);passed++;
await assert.rejects(parseIntegrationBom(' '.repeat(8*1024*1024+1)),/8 MiB/);passed++;
await assert.rejects(mergeModelBom((await mergeModelBom(baseFor('1.7'),model,options)).document,model,options),/already in/);passed++;
await assert.rejects(mergeModelBom(baseFor('1.7'),model,{relationship:'guessed'}),/relationship/);passed++;
const noRoot=baseFor('1.7');delete noRoot.metadata.component;noRoot.dependencies=[];
await assert.rejects(mergeModelBom(noRoot,model,{relationship:'dependency'}),/requires the product/);passed++;
assert.equal((await mergeModelBom(noRoot,model,options)).document.components.length,2);passed++;
const noHash=structuredClone(model);delete noHash.metadata.component.hashes;
await assert.rejects(mergeModelBom(baseFor('1.7'),noHash,options),/SHA-256/);passed++;
const wrongType=structuredClone(model);wrongType.metadata.component.type='library';
await assert.rejects(mergeModelBom(baseFor('1.7'),wrongType,options),/machine-learning-model/);passed++;
await writeFile(dir+'/core-validation.json',JSON.stringify({passed,versions:['1.4','1.5','1.6','1.7'],output:'1.7',preserved:['product inventory','references','model identity','complete source BOM','inline evidence']},null,2));
console.log('BOM integration: '+passed+' version, conservation, collision, reference and rejection cases passed.');
