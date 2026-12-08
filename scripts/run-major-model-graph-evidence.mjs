import {readFile,writeFile,mkdir,link} from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {gzipSync} from 'node:zlib';
import path from 'node:path';
import {fileRecord,wholeFile,sha256,mapLimit} from './major-model-evidence-lib.mjs';
import {getArtifactIrContext} from '../web/lib/artifact-ir-context.js';
import {buildArtifactEvidenceEnvelope} from '../web/lib/artifact-evidence-envelope.js';
import {buildMlBomDocument} from '../web/lib/report-mlbom.js';
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
import {assertSpdx30} from './spdx-30-schema.mjs';
const root='.local-validation/major-model-evidence-20261208',cache=path.join(root,'cache');
const cli=process.argv[2]||'bin/deepbom.mjs';
const manifestPath='corpus/major-model-graphs-2026-12-08.manifest.json';
const plans=JSON.parse(await readFile(manifestPath,'utf8')).artifacts;
const budget=plans.reduce((n,m)=>n+m.file.size_bytes+(m.companions||[]).reduce((s,f)=>s+f.size_bytes,0),0);
if(budget>4*1024**3)throw Error('Supplemental downloads exceed 4 GiB');
await mkdir(path.join(root,'graph-results'),{recursive:true});
const rows=await mapLimit(plans,3,async(model,i)=>{
 const id=sha256(Buffer.from(model.repository+'/'+model.file.path)).slice(0,16),out=path.join(root,'graph-results',id);
 const row={repository:model.repository,revision:model.revision,file:model.file,companions:model.companions||[],analyzer_version:JSON.parse(await readFile('release/version.json','utf8')).base_version,analyzer_channel:'source_checkout',runtime_sources:await Promise.all(['web/lib/model-file.js','web/lib/artifact-bundle.js'].map(async name=>({path:name,sha256:sha256(await readFile(name))}))),analyzer_cli_sha256:sha256(await readFile(cli)),status:'running',model_execution:false};
 try {
  const prior=JSON.parse(await readFile(out+'.receipt.json','utf8'));
  if(prior.revision===row.revision&&prior.analyzer_cli_sha256===row.analyzer_cli_sha256&&JSON.stringify(prior.runtime_sources)===JSON.stringify(row.runtime_sources)&&prior.analyzer_version===row.analyzer_version){console.log(`[${i+1}/${plans.length}] ${model.repository}/${model.file.path}: cached ${prior.status}`);return prior;}
 }catch(error){if(error.code!=='ENOENT')throw error;}
 try{
  const verified=await wholeFile(model,model.file,cache);await mkdir(out,{recursive:true});const local=path.join(out,path.basename(model.file.path));
  try{await link(verified,local);}catch(error){if(error.code!=='EEXIST')throw error;}
  row.verified_companions=[];
  for(const companion of model.companions||[]){
   const bytes=await wholeFile(model,companion,cache),target=path.join(out,path.basename(companion.path));
   try{await link(bytes,target);}catch(error){if(error.code!=='EEXIST')throw error;}
   row.verified_companions.push({path:companion.path,sha256:companion.upstream_sha256,size_bytes:companion.size_bytes});
  }
  const stdout=await new Promise((resolve,reject)=>{
   const child=spawn(process.execPath,[cli,'audit',local,'--scan','full','--json','--expected-sha256',model.file.upstream_sha256],{stdio:['ignore','pipe','pipe']});
   const chunks=[],errors=[];let count=0;const timer=setTimeout(()=>{child.kill('SIGTERM');reject(Error('Analysis timeout after 20 minutes'));},1200000);
   child.stdout.on('data',chunk=>{count+=chunk.length;if(count>128*1024**2){child.kill('SIGTERM');reject(Error('Analysis output exceeds 128 MiB'));}else chunks.push(chunk);});child.stderr.on('data',chunk=>errors.push(chunk));
   child.on('error',error=>{clearTimeout(timer);reject(error);});child.on('close',code=>{clearTimeout(timer);if(code===0)resolve(Buffer.concat(chunks));else reject(Error(Buffer.concat(errors).toString().slice(-8000)));});
  });
  const analysis=JSON.parse(stdout);await writeFile(out+'.analysis.json.gz',gzipSync(stdout,{level:9}));
  row.status='artifact_analyzed';row.format=analysis.format;row.verified_file_sha256=model.file.upstream_sha256;row.analysis_sha256=sha256(stdout);
  row.operator_count=analysis.operator_count??null;row.tensor_count=analysis.tensor_count??null;row.total_macs_decimal=analysis.total_macs_decimal??null;row.mac_assessment=analysis.mac_assessment??null;
  row.external_data_status=analysis.onnx_external_data?.status??null;row.numerical_integrity_status=analysis.tensor_numerical_integrity?.status??null;
  row.finding_count=analysis.findings?.length??0;
  const context=getArtifactIrContext(analysis,{filename:analysis.filename,format:analysis.format,sha256:model.file.upstream_sha256,size:model.file.size_bytes});
  const envelope=buildArtifactEvidenceEnvelope(context.primary_view,{hash:model.file.upstream_sha256,fileSizeBytes:model.file.size_bytes,filename:analysis.filename});
  const generatedAt='2026-12-08T00:00:00.000Z';
  const documents={
   'cyclonedx-1.7':buildMlBomDocument(context.primary_view,{hash:model.file.upstream_sha256,fileSizeBytes:model.file.size_bytes,timestamp:generatedAt,artifactIr:context.artifact_ir}),
   'spdx-2.3':buildSpdxArtifactDocument(envelope,{version:'2.3',generatedAt}),
   'spdx-3.0.1':buildSpdxArtifactDocument(envelope,{version:'3.0.1',generatedAt}),
  };
  row.bom_validation={};
  for(const [standard,document]of Object.entries(documents)){
   ({'cyclonedx-1.7':assertCycloneDx17,'spdx-2.3':assertSpdx23,'spdx-3.0.1':assertSpdx30})[standard](document);
   const bytes=Buffer.from(JSON.stringify(document)+'\n');await writeFile(out+'.'+standard+'.json.gz',gzipSync(bytes,{level:9}));row.bom_validation[standard]={status:'schema_valid',sha256:sha256(bytes)};
  }
 }catch(error){row.status='failed';row.error=String(error.message||error).replaceAll(process.cwd()+'/','');}
 await writeFile(out+'.receipt.json',JSON.stringify(row,null,2)+'\n');console.log(`[${i+1}/${plans.length}] ${model.repository}/${model.file.path}: ${row.status}${row.error?' '+row.error.slice(0,350):''}`);return row;
});
await writeFile(path.join(root,'graph-evidence.json'),JSON.stringify({schema:'deepbom.major_model_graph_evidence.v1',generated_at:new Date().toISOString(),selected_download_bytes:budget,model_execution:false,rows},null,2)+'\n');
if(rows.some(r=>r.status==='failed'))process.exitCode=1;
