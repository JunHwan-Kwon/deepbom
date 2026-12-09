import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,readdir} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {embeddedEvidence,EXTENDED_EVIDENCE_SCHEMA} from '../web/lib/bom-variants.js';
import {modelBomGenerationRecipe} from './model-bom-generation-recipe.mjs';
import {validateStandardBom} from '../web/lib/bom-input.js';
const args=process.argv.slice(2),mode=args.shift();assert(['build','check'].includes(mode));
const opt=(name,fallback)=>{const i=args.indexOf(name);return i<0?fallback:args[i+1];};
const id=opt('--id','2026-12-08-full-analysis'),source=opt('--snapshot','2026-12-08-meta-access'),full=opt('--full-dir','.local-validation/model-bom-extended-20261208/full');
const base=`evidence/models/variants/${id}`,raw=p=>'https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/'+p;
const hash=b=>createHash('sha256').update(b).digest('hex'),encode=v=>JSON.stringify(v)+'\n';
const prior=JSON.parse(await readFile(`evidence/models/boms/${source}/catalog.json`,'utf8'));
const generatedAt=opt('--timestamp','2026-12-08T06:21:19Z');
const {generator,standardBom,attachExtendedEvidence}=modelBomGenerationRecipe({path:'scripts/model-evidence-variants.mjs',sha256:hash(await readFile(new URL(import.meta.url))),recorded:mode==='check'?JSON.parse(await readFile(`${base}/catalog.json`)).generator:null});
const standards=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'];
async function save(p,bytes){bytes=Buffer.isBuffer(bytes)?bytes:Buffer.from(bytes);assert(bytes.length<95*1024**2,`GitHub file exceeds limit: ${p}`);if(mode==='build')await writeFile(p,bytes);else assert.deepEqual(await readFile(p),bytes,`Published variant changed: ${p}`);return {path:p,url:raw(p),sha256:hash(bytes),bytes:bytes.length};}
function blockValue(b){assert.equal(b.encoding,'gzip+base64');const zipped=Buffer.from(b.content,'base64');assert.equal(hash(zipped),b.compressed_sha256);const bytes=gunzipSync(zipped,{maxOutputLength:512*1024**2});assert.equal(bytes.length,b.byte_length);assert.equal(hash(bytes),b.sha256);return JSON.parse(bytes);}
let documents=0,artifactCount=0,tensorCount=0;
const catalog={schema:'deepbom.model_bom_variants.v1',id,source_snapshot:source,generated_at:generatedAt,generator,variants:['standard','extended'],interpretation:'Standard uses native fields. Extended adds all recorded analysis JSON in standards-permitted properties or annotations. Inspection scope is unchanged; unavailable inputs and unperformed checks remain explicit. Original weights are not embedded.',models:[]};
if(mode==='build')await mkdir(base,{recursive:true});
for(const model of prior.models){
 const dir=`${base}/${model.directory}`;if(mode==='build')await mkdir(dir,{recursive:true});
 const original=JSON.parse(await readFile(model.evidence.path,'utf8'));let payload;
 if(mode==='build'){
  const index=JSON.parse(await readFile(`${full}/${model.directory}/index.json`,'utf8'));assert.equal(index.repository,model.repository);assert.equal(index.revision,model.revision);assert.equal(index.snapshot_id,source);
  const blocks=[];
  for(const b of index.blocks){let compressed=await readFile(`${full}/${model.directory}/${b.file}`);assert.equal(hash(compressed),b.compressed_sha256);let bytes=gunzipSync(compressed);assert.equal(hash(bytes),b.sha256);
   if(b.file.startsWith('graph-')){const data=JSON.parse(bytes);if(data.analysis){const g=data.recorded_receipt,key=hash(Buffer.from(g.repository+'/'+g.file.path)).slice(0,16);const sourceBytes=gunzipSync(await readFile(`.local-validation/major-model-evidence-20261208/graph-results/${key}.analysis.json.gz`));assert.equal(hash(sourceBytes),g.analysis_sha256);assert.deepEqual(JSON.parse(sourceBytes),data.analysis);data.original_analysis_json=sourceBytes.toString('utf8');bytes=Buffer.from(JSON.stringify(data));compressed=gzipSync(bytes,{level:9});}}
   blocks.push({name:b.file.replace(/\.json\.gz$/,''),media_type:'application/json',encoding:'gzip+base64',sha256:hash(bytes),byte_length:bytes.length,compressed_sha256:hash(compressed),content:compressed.toString('base64')});} 
  const bytes=Buffer.from(JSON.stringify(original)),zipped=gzipSync(bytes,{level:9});blocks.push({name:'receipt-context',media_type:'application/json',encoding:'gzip+base64',sha256:hash(bytes),byte_length:bytes.length,compressed_sha256:hash(zipped),content:zipped.toString('base64')});
  payload={schema:EXTENDED_EVIDENCE_SCHEMA,scope:catalog.interpretation,source_snapshot:source,repository:model.repository,revision:model.revision,recovery:index,blocks};
 }else payload=embeddedEvidence(JSON.parse(await readFile(`${dir}/cyclonedx-1.7.extended.json`,'utf8')));
 assert.equal(payload.repository,model.repository);assert.equal(payload.revision,model.revision);
 assert.equal(new Set(payload.blocks.map(b=>b.name)).size,payload.blocks.length,'Duplicate block names');
 const artifacts=[],graphs=[];let modelData,context;
 for(const block of payload.blocks){const data=blockValue(block);
  if(data.schema==='deepbom.complete_artifact_analysis.v1'){
   const receipt=original.inspection_receipt.files.find(f=>f.path===data.path);assert(receipt);assert.deepEqual(data.recorded_receipt,receipt);assert.equal(hash(Buffer.from(JSON.stringify(data.structure_analysis))),receipt.structure_analysis_sha256);assert.equal(data.structure_analysis.tensors.length,receipt.tensor_count);
   if(receipt.verified_file_sha256){assert(data.payload_analysis);for(const [k,v]of Object.entries(receipt.numerical_integrity))assert.deepEqual(data.payload_analysis.tensor_numerical_integrity[k]??null,v);}else assert.equal(data.payload_analysis,null);
   artifacts.push(data.path);artifactCount++;tensorCount+=data.structure_analysis.tensors.length;
  }else if(data.schema==='deepbom.complete_model_analysis.v1')modelData=data;
  else if(data.schema==='deepbom.complete_graph_analysis.v1'){graphs.push(data.recorded_receipt);assert.equal(Boolean(data.analysis),data.recorded_receipt.status==='artifact_analyzed');if(data.analysis){assert.equal(hash(Buffer.from(data.original_analysis_json)),data.recorded_receipt.analysis_sha256);assert.deepEqual(JSON.parse(data.original_analysis_json),data.analysis);}}
  else if(block.name==='receipt-context')context=data;
  else throw Error('Unexpected evidence block');
 }
 assert.deepEqual(context,original);assert.deepEqual(artifacts.sort(),original.inspection_receipt.files.map(f=>f.path).sort());assert.deepEqual(graphs,original.supplemental_artifacts);
 assert(modelData);assert.deepEqual(modelData.inspection_receipt,original.inspection_receipt);
 assert.deepEqual(modelData.metadata.map(m=>m.identity),original.inspection_receipt.metadata);
 if(original.inspection_receipt.architecture?.contract_sha256)assert.equal(hash(Buffer.from(JSON.stringify(modelData.architecture))),original.inspection_receipt.architecture.contract_sha256);
 if(original.inspection_receipt.quantization?.contract_sha256)assert.equal(hash(Buffer.from(JSON.stringify(modelData.quantization))),original.inspection_receipt.quantization.contract_sha256);
 const downloads={standard:{},extended:{}};
 for(const standard of standards){
  const old=JSON.parse(await readFile(model.downloads[standard].path,'utf8')),basic=standardBom(old);
  if(basic.metadata)basic.metadata.timestamp=generatedAt;if(basic.creationInfo)basic.creationInfo.created=generatedAt;
  for(const n of basic['@graph']||[])if(n.type==='CreationInfo')n.created=generatedAt;
  assert(!JSON.stringify(basic).includes('deepbom:'));
  const extended=attachExtendedEvidence(basic,payload);
  for(const [variant,doc]of Object.entries({standard:basic,extended})){
   validateStandardBom(doc,standard);
   if(variant==='extended')assert.deepEqual(embeddedEvidence(doc),payload);
   downloads[variant][standard]=await save(`${dir}/${standard}.${variant}.json`,encode(doc));documents++;
  }
 }
 const evidence=await save(`${dir}/analysis-index.json`,encode({...payload,blocks:payload.blocks.map(({content,...record})=>record)}));
 const lines=[`# ${model.repository}: Standard and Extended BOMs`,'',`Revision: \`${model.revision}\`. Inspection status: **${model.status}**.`, '',catalog.interpretation,'','| Format | Standard | Extended (complete analysis included) |','| --- | --- | --- |',...standards.map(s=>`| ${s} | [Download JSON](${downloads.standard[s].url}) | [Download JSON](${downloads.extended[s].url}) |`),'','Extended contains complete per-artifact structure results, per-tensor records, payload scan results where performed, full configuration declarations, architecture/quantization contracts, independent checks and supplemental graph analysis. Missing or unsupported inspections are recorded, not fabricated.','',`[Block hashes and recovery provenance](analysis-index.json) · [Original receipt](${model.evidence.url})`,'','Recover every block without DEEPBOM or network access:','','```sh',`python3 scripts/extract-extended-bom.py ${dir}/cyclonedx-1.7.extended.json --output extracted-analysis`,'```','','SPDX 3.0.1 retains Core, Software and SimpleLicensing. An AI profile is not claimed without its required declarations. See [format documentation](../../../../../docs/BOM_VARIANTS.md).',''];
 await save(`${dir}/README.md`,lines.join('\n'));
 catalog.models.push({repository:model.repository,revision:model.revision,directory:model.directory,status:model.status,artifact_analyses:artifacts.length,evidence_blocks:payload.blocks.length,analysis_index:evidence,downloads});
 console.log(`${model.repository}: six schema-valid BOMs, ${artifacts.length} full artifact records conserved`);
}
await save(`${base}/catalog.json`,JSON.stringify(catalog,null,2)+'\n');
await save(`${base}/README.md`,['# Standard and Extended model BOMs','',`${catalog.models.length} models · ${documents} validated documents · ${artifactCount} complete artifact analyses · ${tensorCount} serialized tensor records.`,'',catalog.interpretation,'','[Machine-readable downloads and SHA-256 hashes](catalog.json) · [Format and extraction instructions](../../../../docs/BOM_VARIANTS.md)','','| Model | Scope | Downloads |','| --- | --- | --- |',...catalog.models.map(m=>`| ${m.repository} | ${m.status} | [Three standards × two variants](${m.directory}/README.md) |`),''].join('\n'));
console.log(`Verified ${documents} BOMs; ${artifactCount} complete artifact analyses; ${tensorCount} serialized tensor records.`);
