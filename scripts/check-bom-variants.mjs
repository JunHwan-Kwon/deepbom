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
