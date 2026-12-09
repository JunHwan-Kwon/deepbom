import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {embeddedEvidence} from '../web/lib/bom-variants.js';
import {modelBomGenerationRecipe} from './model-bom-generation-recipe.mjs';
import {validateStandardBom} from '../web/lib/bom-input.js';
const args=process.argv.slice(2),check=args.includes('--check'),checkpoint=args.find(a=>!a.startsWith('--'))||'2026-12-08-progress-01';
assert(/^[a-zA-Z0-9-]+$/.test(checkpoint));
const base=`evidence/models/payload-checks/${checkpoint}`,out=`${base}/boms`,sha=b=>createHash('sha256').update(b).digest('hex');
const catalogBytes=await readFile(`${base}/catalog.json`),payloads=JSON.parse(catalogBytes);
const {generator,standardBom,attachExtendedEvidence}=modelBomGenerationRecipe({path:'scripts/build-payload-checkpoint-boms.mjs',sha256:sha(await readFile(new URL(import.meta.url))),recorded:check?JSON.parse(await readFile(`${out}/catalog.json`)).generator:null});
const previous=JSON.parse(await readFile('evidence/models/variants/2026-12-08-full-analysis/catalog.json'));
const observations=JSON.parse(await readFile('evidence/models/observations/2026-12-08-expanded/catalog.json'));
const raw=p=>'https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/'+p;
const timestamp=new Date(payloads.captured_at).toISOString().replace(/\.\d+Z$/,'Z');
const formats=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'];let documents=0;
async function save(path,value){const bytes=Buffer.from(JSON.stringify(value)+'\n');assert(bytes.length<48*1024**2,'BOM exceeds 48 MiB');if(check)assert.deepEqual(await readFile(path),bytes);else await writeFile(path,bytes);return {path,url:raw(path),sha256:sha(bytes),bytes:bytes.length};}
function block(name,compressed){const decoded=gunzipSync(compressed);return {name,media_type:'application/json',encoding:'gzip+base64',content:compressed.toString('base64'),compressed_sha256:sha(compressed),byte_length:decoded.length,sha256:sha(decoded)};}
function updateNative(document,model){
 let doc=standardBom(document);const hashes=new Map(model.files.map(f=>[f.path,f.verified_file_sha256]));
 const note=`Full-payload checkpoint ${checkpoint}: every selected weight file (${model.completed_files}) was hashed and scanned. Stored codes do not imply reconstructed floating weights. Prior inspection evidence remains historical. Receipts: ${raw(`${base}/catalog.json`)}.`;
 if(doc.bomFormat==='CycloneDX'){
  doc.metadata.timestamp=timestamp;doc.metadata.component.description=note;
  doc.metadata.component.externalReferences.push({type:'evidence',url:raw(`${base}/catalog.json`),hashes:[{alg:'SHA-256',content:sha(catalogBytes)}]});
  for(const c of doc.components||[])if(hashes.has(c.name))c.hashes=[{alg:'SHA-256',content:hashes.get(c.name)}];
 }else if(doc.spdxVersion==='SPDX-2.3'){
  doc.creationInfo.created=timestamp;doc.comment=note;doc.documentNamespace=`https://deepbom.org/spdx/payload/${sha(Buffer.from(model.repository+model.revision+checkpoint))}`;
  for(const p of doc.packages||[])if(hashes.has(p.name))p.checksums=[{algorithm:'SHA256',checksumValue:hashes.get(p.name)}];
 }else{
  const replacements=new Map(doc['@graph'].filter(n=>n.spdxId).map(n=>[n.spdxId,`https://deepbom.org/spdx/payload/${sha(Buffer.from(checkpoint+model.repository+n.spdxId))}`]));
  const replace=v=>typeof v==='string'?(replacements.get(v)||v):Array.isArray(v)?v.map(replace):v&&typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,replace(x)])):v;
  doc=replace(doc);
  for(const n of doc['@graph']){
   if(n.type==='CreationInfo')n.created=timestamp;
   if(n.type==='SpdxDocument')n.comment=note;
   if(n.type==='software_File'&&hashes.has(n.name))n.verifiedUsing=[{type:'Hash',algorithm:'sha256',hashValue:hashes.get(n.name)}];
  }
 }
 for(const [name,hash]of hashes){const observed=doc.bomFormat==='CycloneDX'?doc.components.find(c=>c.name===name)?.hashes?.[0]?.content:doc.spdxVersion==='SPDX-2.3'?doc.packages.find(p=>p.name===name)?.checksums?.[0]?.checksumValue:doc['@graph'].find(n=>n.type==='software_File'&&n.name===name)?.verifiedUsing?.[0]?.hashValue;assert.equal(observed,hash,'Verified file hash must reach native standard field');}
 return doc;
}
if(!check)await mkdir(out,{recursive:true});
const result={schema:'deepbom.payload_checkpoint_boms.v1',checkpoint,generator,source_catalog_sha256:sha(catalogBytes),models:[]};
for(const model of payloads.models.filter(m=>m.status==='complete')){
 const prior=previous.models.find(m=>m.repository===model.repository),observed=observations.models.find(m=>m.repository===model.repository);assert.equal(model.revision,prior.revision);
 const directory=`${out}/${prior.directory}`;if(!check)await mkdir(directory,{recursive:true});
 const old=JSON.parse(await readFile(prior.downloads.extended['cyclonedx-1.7'].path)),payload=structuredClone(embeddedEvidence(old));
 const compressed=await readFile(`evidence/models/observations/2026-12-08-expanded/${observed.file}`);assert.equal(sha(compressed),observed.sha256);payload.blocks.push(block('updated-observations',compressed));
 for(const f of model.files){
  const bytes=await readFile(`${base}/${f.file}`);assert.equal(sha(bytes),f.sha256);const r=JSON.parse(gunzipSync(bytes));assert.equal(r.repository,model.repository);assert.equal(r.revision,model.revision);assert.equal(r.bytes_read,r.size_bytes);assert.equal(r.verified_file_sha256,f.verified_file_sha256);
  payload.blocks.push(block('full-payload-'+sha(Buffer.from(f.path)).slice(0,24),bytes));
 }
 payload.latest_payload_checkpoint=checkpoint;payload.scope='Original complete analyses remain as historical evidence. updated-observations contains current structure and declaration interpretation; full-payload-* blocks contain every selected weight file scanned at this checkpoint. Whole-file and per-tensor identities bind the evidence. Stored integer codes do not imply reconstructed floating weights.';
 assert.equal(new Set(payload.blocks.map(b=>b.name)).size,payload.blocks.length);
 const downloads={standard:{},extended:{}};
 for(const format of formats){
  const original=JSON.parse(await readFile(prior.downloads.standard[format].path));const basic=updateNative(original,model),extended=attachExtendedEvidence(basic,payload);
  for(const [variant,doc]of Object.entries({standard:basic,extended})){
   validateStandardBom(doc,format);if(variant==='extended')assert.deepEqual(embeddedEvidence(doc),payload);else assert(!JSON.stringify(doc).includes('deepbom:'));
   downloads[variant][format]=await save(`${directory}/${format}.${variant}.json`,doc);documents++;
  }
 }
 result.models.push({repository:model.repository,revision:model.revision,checkpoint,completed_files:model.completed_files,downloads});
 console.log(model.repository,'six BOMs; native verified hashes and all payload records retained');
}
await save(`${out}/catalog.json`,result);console.log('Validated',documents,'updated Standard/Extended BOMs.');
