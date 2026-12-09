import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {buildBomVariant,embeddedEvidence,decodeEvidenceBlock} from '../web/lib/bom-variants.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
const dir='.local-validation/bom-variants';await mkdir(dir,{recursive:true});
const fixture='scripts/fixtures/artifact-metadata/observable.safetensors';
const cli=(format,variant)=>{const r=spawnSync(process.execPath,['bin/deepbom.mjs','audit',fixture,'--scan','structure',...(format==='json'?[]:['--timestamp','2026-12-08T12:00:00Z']),'--output-format',format,...(variant?['--bom-variant',variant]:[])],{encoding:'utf8',maxBuffer:64*1024**2});assert.equal(r.status,0,r.stderr);return JSON.parse(r.stdout);};
const analysis=cli('json');
for(const [format,standard]of [['cyclonedx','cyclonedx-1.7'],['spdx','spdx-2.3'],['spdx-3.0.1','spdx-3.0.1']]){
 const basic=cli(format,'standard'),extended=cli(format,'extended');validateStandardBom(basic,standard);validateStandardBom(extended,standard);
 assert(!JSON.stringify(basic).includes('deepbom:'));assert(!JSON.stringify(basic).includes('deepbom.bom_extended_evidence'));
 const embedded=embeddedEvidence(extended);const restored=await decodeEvidenceBlock(embedded.blocks[0]);assert.deepEqual(restored.analysis,analysis,'Every emitted analyzer JSON field must survive');
 assert(restored.evidence.envelope);assert(restored.source_bom);
 const bad=structuredClone(embedded.blocks[0]);bad.sha256='0'.repeat(64);await assert.rejects(()=>decodeEvidenceBlock(bad),/hash mismatch/);
 const undersized=structuredClone(embedded.blocks[0]);undersized.byte_length--;await assert.rejects(()=>decodeEvidenceBlock(undersized),/size|exceeds/);
 const unknown={...analysis,future_field:{unicode:'텐서 Δ',empty:[],zero:0,no:false,nullable:null,exact_decimal:'9007199254740993123456789'}};
 const updated=await buildBomVariant(restored.source_bom,{variant:'extended',analysis:unknown});assert.deepEqual((await decodeEvidenceBlock(embeddedEvidence(updated).blocks[0])).analysis,unknown);
 await writeFile(`${dir}/${standard}.standard.json`,JSON.stringify(basic));await writeFile(`${dir}/${standard}.extended.json`,JSON.stringify(extended));
 console.log(`${standard}: native schema, semantic references, exact analysis round trip, future fields and tamper rejection passed`);
}

// Authoring receipts enumerate the document itself. Both variant projections
// must remap this self reference and publisher references without editing text.
const {runBomInputProbes}=await import('./bom-input-probes.mjs');
const {applyBomInput}=await import('../web/lib/bom-input.js');
const probes=runBomInputProbes(),declared=structuredClone(probes.documents[2].document);
const doc=declared['@graph'].find(row=>row.type==='SpdxDocument'),old=doc.spdxId;
declared['@graph'].push({type:'Annotation',spdxId:'https://example.invalid/document-note',creationInfo:doc.creationInfo,subject:old,annotationType:'other',statement:old});
doc.element.push('https://example.invalid/document-note');validateStandardBom(declared,'spdx-3.0.1');
for(const variant of ['standard','extended']){
 const projected=await buildBomVariant(declared,{variant,analysis});validateStandardBom(projected,'spdx-3.0.1');
 const id=projected['@graph'].find(row=>row.type==='SpdxDocument').spdxId;
 const note=projected['@graph'].find(row=>row.spdxId==='https://example.invalid/document-note');
 assert.equal(note.subject,id);assert.equal(note.statement,old,'publisher literal text is not a reference');
 assert(projected['@graph'].find(row=>row.type==='SpdxDocument').element.includes(id));
 if(variant==='extended')assert.deepEqual((await decodeEvidenceBlock(embeddedEvidence(projected).blocks[0])).source_bom,declared);
}
const extra={...probes.inputs[2].input,source:{name:'Additional note'},subject:{},document:{}};
const again=applyBomInput(declared,extra,probes.envelope);validateStandardBom(again,'spdx-3.0.1');
assert.equal(again['@graph'].find(row=>row.spdxId==='https://example.invalid/document-note').subject,again['@graph'].find(row=>row.type==='SpdxDocument').spdxId);
console.log('SPDX authoring, standard/extended self references, annotation references and literal preservation passed.');

const sourceCdx=probes.documents[0].document;
const standardCdx=await buildBomVariant(sourceCdx,{variant:'standard'});
const extendedCdx=await buildBomVariant(sourceCdx,{variant:'extended',analysis});
for(const projected of [standardCdx,extendedCdx]){
 validateStandardBom(projected,'cyclonedx-1.7');assert.match(projected.serialNumber,/^urn:uuid:/);
 assert.notEqual(projected.serialNumber,sourceCdx.serialNumber);
}
assert.notEqual(standardCdx.serialNumber,extendedCdx.serialNumber);
assert.equal((await buildBomVariant(sourceCdx,{variant:'extended',analysis})).serialNumber,extendedCdx.serialNumber);
console.log('CycloneDX projections receive distinct deterministic document identities.');

// Historical catalogs keep their original producer and exact byte recipe.
const {modelBomGenerationRecipe}=await import('./model-bom-generation-recipe.mjs');
const generatorPath='scripts/build-payload-checkpoint-boms.mjs';
const historical={path:generatorPath,sha256:'845fda2e87d8bd1aad22c12de09ac5123236b6c52760b4786ff560c654293947'};
const historicalRecipe=modelBomGenerationRecipe({path:generatorPath,sha256:'f'.repeat(64),recorded:historical});
assert.deepEqual(historicalRecipe.generator,historical);
const recipeDocument=JSON.parse(await readFile(`${dir}/cyclonedx-1.7.standard.json`));
const recipePayload=embeddedEvidence(JSON.parse(await readFile(`${dir}/cyclonedx-1.7.extended.json`)));
assert(!Object.hasOwn(historicalRecipe.standardBom(recipeDocument),'serialNumber'));
assert(!Object.hasOwn(historicalRecipe.attachExtendedEvidence(recipeDocument,recipePayload),'serialNumber'));
const currentRecipe=modelBomGenerationRecipe({path:generatorPath,sha256:'a'.repeat(64)});
assert(currentRecipe.generator.recipe);assert(currentRecipe.standardBom(recipeDocument).serialNumber);
assert(currentRecipe.attachExtendedEvidence(recipeDocument,recipePayload).serialNumber);
const replay=modelBomGenerationRecipe({path:generatorPath,sha256:'b'.repeat(64),recorded:currentRecipe.generator});
assert.deepEqual(replay.generator,currentRecipe.generator);
assert.deepEqual(replay.standardBom(recipeDocument),currentRecipe.standardBom(recipeDocument));
assert.throws(()=>modelBomGenerationRecipe({path:generatorPath,recorded:{...historical,sha256:'f'.repeat(64)}}),/Unrecognized historical/);
assert.throws(()=>modelBomGenerationRecipe({path:generatorPath,recorded:{...historical,recipe:'unknown'}}),/Unsupported BOM generation recipe/);
console.log('Historical byte recipes, immutable producer metadata and current document identities passed.');

assert.throws(()=>modelBomGenerationRecipe({path:generatorPath,recorded:{...historical,recipe:''}}),/Unsupported BOM generation recipe/);
