import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {getArtifactIrContext} from '../web/lib/artifact-ir-context.js';
import {buildWeightIr} from '../web/lib/weight-ir.js';
const hash=b=>createHash('sha256').update(b).digest('hex');
const root='.local-validation/major-model-evidence-20261208';
const source=JSON.parse(gunzipSync(await readFile('evidence/models/runs/2026-12-08-meta-access/evidence.json.gz')));
for(const row of source.supplemental_graph_evidence.rows.filter(r=>r.format==='tflite')){
 const bytes=new Uint8Array(await readFile(`${root}/cache/full/${row.verified_file_sha256}`));if(hash(bytes)!==row.verified_file_sha256)throw Error('Artifact hash mismatch');
 const id=hash(Buffer.from(row.repository+'/'+row.file.path)).slice(0,16),raw=gunzipSync(await readFile(`${root}/graph-results/${id}.analysis.json.gz`));if(hash(raw)!==row.analysis_sha256)throw Error('Graph analysis hash mismatch');
 const analysis=JSON.parse(raw);analysis.model_sha256=row.verified_file_sha256;
 const model=getArtifactIrContext(analysis,{filename:analysis.filename,format:analysis.format,sha256:row.verified_file_sha256,size:bytes.length}).model_ir;
 const weights=await buildWeightIr(model,analysis,bytes,{maxValues:Number.MAX_SAFE_INTEGER});
 if(weights.tensors.some(t=>t.reason==='value_budget_exceeded'))throw Error('Full scan exhausted value budget');
 const producer=await Promise.all(['scripts/scan-selected-tflite-payload.mjs','web/lib/weight-ir.js','web/lib/numerical-ir/weight-sources.js'].map(async path=>({path,sha256:hash(await readFile(path))})));
 const result={schema:'deepbom.selected_graph_weight_payload.v1',repository:row.repository,revision:row.revision,path:row.file.path,verified_file_sha256:row.verified_file_sha256,source_analysis_sha256:row.analysis_sha256,weights,producer,model_execution:false};
 const output='.local-validation/full-payload-20261208/external-results';await mkdir(output,{recursive:true});await writeFile(`${output}/${id}.tflite.json.gz`,gzipSync(Buffer.from(JSON.stringify(result)),{level:9}));
 console.log(row.repository,row.file.path,'complete weight evidence',weights.tensors.length,'records');
}
