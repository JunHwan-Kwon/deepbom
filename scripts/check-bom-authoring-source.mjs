import assert from 'node:assert/strict';
import {writeFile,mkdir} from 'node:fs/promises';
import {spawnSync} from 'node:child_process';
import {runBomInputProbes} from './bom-input-probes.mjs';
import {parseBomInput,applyBomInput,validateStandardBom} from '../web/lib/bom-input.js';
import {bomSourceProfile} from '../web/lib/bom-authoring-source.js';
const {inputs,envelope}=runBomInputProbes();let bad=0;
const dir='.local-validation/bom-authoring-source';await mkdir(dir,{recursive:true});
for(const {standard,input,base}of inputs){
 const claim_sources=[];
 for(const key of ['subject','document','ai_package'])for(const field of Object.keys(input[key]||{}))claim_sources.push({input_pointer:`/${key}/${field}`,source:'https://example.invalid/release',revision_or_sha256:null,locator:field,claim:'Synthetic declared '+field,status:'DECLARED_UNVERIFIED'});
 const declared={...input,authoring:{claim_sources,unresolved:[{claim:'Training provenance',reason:'No training records supplied'}]}};
 const markdown='# Example company\n\nSource: https://example.invalid/release\n\n```deepbom-bom-input\n'+JSON.stringify(declared)+'\n```\n';
 const parsed=parseBomInput(markdown);assert(parsed.authoring.source_profile.includes('Example company'));assert.match(parsed.authoring.source_profile_sha256,/^[a-f0-9]{64}$/);
 const doc=applyBomInput(base,markdown,envelope);validateStandardBom(doc,standard);assert(JSON.stringify(doc).includes('No training records supplied'));
 const file=dir+'/'+standard+'.md';await writeFile(file,markdown);
 const r=spawnSync(process.execPath,['bin/deepbom.mjs','audit','scripts/fixtures/artifact-metadata/observable.onnx','--output-format',standard==='cyclonedx-1.7'?'cyclonedx':standard==='spdx-2.3'?'spdx':'spdx-3.0.1','--bom-input',file],{encoding:'utf8',maxBuffer:8*1024*1024});assert.equal(r.status,0,r.stderr);validateStandardBom(JSON.parse(r.stdout),standard);
 for(const mutation of [x=>x.authoring.claim_sources.pop(),x=>x.authoring.claim_sources[0].input_pointer='/subject/missing',x=>x.authoring.claim_sources[0].status='VERIFIED',x=>delete x.authoring.claim_sources[0].revision_or_sha256,x=>x.authoring.unresolved=[{claim:'unknown'}],x=>x.authoring.source_profile_sha256='0'.repeat(64)]){
  const changed=structuredClone(parsed);mutation(changed);assert.throws(()=>parseBomInput(changed),/BOM authoring/);bad++;
 }
 assert.throws(()=>parseBomInput(markdown+markdown),/exactly one/);bad++;
 assert.throws(()=>parseBomInput('# Only links\nhttps://example.invalid'),/exactly one/);bad++;
 const blank=bomSourceProfile({...input,source:{name:'',uri:null},subject:{},document:{}});assert(blank.includes('```deepbom-bom-input'));assert.throws(()=>parseBomInput(blank),/source.name/);
}
console.log(JSON.stringify({standards:3,cli_markdown_exports:3,negative_cases:bad,profile_hash:true,claim_coverage:true,unresolved_preserved:true}));
