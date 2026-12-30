import {canonicalTask,taskEvidenceForGraph,tasksForEntry} from '../web/lib/model-task.js';
import {graphObservations,observedGraphDifferences,neighborhoodVariants,summarizeOutputRanges} from '../web/lib/search-graph-observations.js';
import {groupFeatureRows,featureDifferenceSummary} from '../web/lib/search-feature-groups.js';
import {overviewResolutionGroups} from '../web/lib/overview-resolution.js';
import {operatorFamily} from '../web/lib/operator-family.js';
import {featureRuns} from '../web/lib/search-feature-view.js';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {findingReferences} from '../web/lib/findings-viewer.js';
import {parseModelQuery,matchModelEntry} from '../web/lib/model-query.js';
import {validateGraph,explainGraphSearch,compareGraphSummaries,graphSummary} from '../web/lib/model-search-graph.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
assert.deepEqual(findingReferences({op_index:null,tensor_index:null},{operators:[{index:0}],tensors:[{index:0}]}),{opIndices:[],tensorIndices:[]});
assert.deepEqual(parseModelQuery('constructor __proto__').terms,['constructor','__proto__']);
assert.deepEqual(parseModelQuery('constructor __proto__').filters,[]);
assert.equal(parseModelQuery('int8').filters[0].label,'8-bit integer storage present (INT8 or UINT8)');
const discovery=await read('web/data/discovery.json'),entries=discovery.entries;
for(const entry of entries)if(entry.facts?.bytes!=null){assert(Number.isSafeInteger(entry.facts.bytes));assert(discovery.size_sources[entry.facts.bytes_source]);}
for(const [title,bytes] of [['BAAI/bge-small-en-v1.5',133466304],['sentence-transformers/all-MiniLM-L6-v2',90868376],['Qwen/Qwen2.5-0.5B-Instruct-GGUF',5372532320]])assert.equal(entries.find(e=>e.title===title).facts.bytes,bytes,'Partial metadata must not replace a complete file inventory');
const matches=q=>entries.filter(e=>matchModelEntry(e,parseModelQuery(q))==='match');
assert(matches('yolo').some(e=>e.title==='onnxmodelzoo/tinyyolov2-8'));
assert(matches('yolo').some(e=>e.title==='onnxmodelzoo/yolov4'));
assert(!matches('8b').some(e=>/0\.8b/i.test(e.title)));
assert.equal(matches('face detection')[0].facts.tasks[0].declared_task,'face detection');
// Every public result has either a bounded inventory or explicit missing facts.
assert.equal(entries.filter(e=>e.kind==='model').length,134);
for(const e of entries.filter(e=>e.kind==='model')){
 assert(e.facts);
 if(e.facts.tensor_count!=null)assert.equal(e.facts.dtype_inventory.reduce((n,[,count])=>n+count,0),e.facts.tensor_count,e.title);
 else {assert.equal(e.facts.bytes,null);assert.equal(e.facts.storage,null);}
}
for(const [name,count,files,bytes]of [['black-forest-labs/flux-3-image-klein',3479,9,43291579408],['mistralai/Mistral-Large-4-1T-A52B',56563,54,1060554587912],['mistralai/Mistral-Large-4-1T-A52B-NVFP4',111091,32,610042251312]]){
 const e=entries.find(e=>e.title===name),f=e.facts;assert.equal(e.format,'safetensors');assert.equal(f.tensor_count,count);assert.equal(f.file_count,files);assert.equal(f.bytes,bytes);assert.equal(f.operator_count,null);assert.equal(e.structure,null);
 const observation=JSON.parse(gunzipSync(await readFile(f.evidence_source.path)));
 assert.equal(observation.repository,e.title);assert.equal(observation.revision,e.revision);
 assert.equal(observation.observed_structure.tensor_count,count);
}
assert.equal(matches('flux-3-image-klein task:image-to-image fp8').length,1);
assert.equal(matchModelEntry(entries.find(e=>e.title==='BAAI/bge-m3'),parseModelQuery('fp16')),'unknown','Metadata-only entries must not imply an observed dtype');

for(const query of ['vla','vision language action'])for(const name of ['lerobot/smolvla_base','openvla/openvla-7b'])assert(matches(query).some(e=>e.title===name),query+' '+name);
for(const query of ['vlm','vision language'])for(const name of ['Qwen/Qwen3-VL-2B-Instruct','HuggingFaceTB/SmolVLM2-500M-Video-Instruct'])assert(matches(query).some(e=>e.title===name),query+' '+name);
assert.equal(matchModelEntry({kind:'model',title:'Robot policy',facts:{declared_tasks:['robotics']}},parseModelQuery('vla')),'no','Robotics alone does not declare a vision-language-action model');
for(const [name,count,files,bytes]of [['Qwen/Qwen3-VL-2B-Instruct',625,1,4255140312],['lerobot/smolvla_base',512,3,906713800],['openvla/openvla-7b',982,3,15082600824]]){
 const e=entries.find(e=>e.title===name);assert.equal(e.facts.tensor_count,count);assert.equal(e.facts.file_count,files);assert.equal(e.facts.bytes,bytes);
 assert.equal(e.facts.operator_count,null);assert.equal(e.artifact_sha256,null);const bom=await read('web'+e.bom);assert.equal(bom.metadata.component.version,e.revision,'Inventory BOM binds this revision');assert(!bom.metadata.component.hashes);assert(bom.components.every(c=>!c.hashes),'Header-only inventory does not invent full-file hashes');
}

assert(matches('classification int8').some(e=>e.title==='onnxmodelzoo/mobilenetv2-12-int8'));
assert.deepEqual(matches('task:classification int8'),matches('classification int8'));
assert.deepEqual(matches('image classification'),matches('task:image-classification'));
assert.deepEqual(matches('classifier int8'),matches('classification int8'));
assert(matches('image classification int8').every(e=>matches('classification int8').includes(e)));
assert(!matches('image classification int8').some(e=>e.title==='onnx-community/BERT-tiny-RAID-ONNX'),'Text classification must not become image classification');
for(const name of ['google/tflite-mobilenet-v2-int8','google/tflite-efficientnet-lite0-int8']){
 const entry=entries.find(e=>e.title===name);assert(matches('classification int8').includes(entry));
 assert.equal(entry.facts.declared_tasks.length,0,'Inference cannot alter source declarations');
 assert.equal(entry.facts.tasks[0].basis,'inferred');assert(entry.facts.tasks[0].profile);
 assert(!matches('declared-task:classification int8').includes(entry));
}
for(const [query,names]of [['segmentation',['BritishWerewolf/U-2-Netp','onnx-community/mediapipe_selfie_segmentation_landscape','litert-community/MediaPipe-ImageSegmenter-DeepLab-V3','litert-community/MediaPipe-ImageSegmenter-Selfie-Square']],['detector',['onnxmodelzoo/tinyyolov2-8','onnxmodelzoo/yolov4','onnxmodelzoo/ssd_mobilenet_v1_12','google/tflite-blazeface-short-fp16']]])for(const name of names){
 const e=entries.find(e=>e.title===name);assert(matches(query).includes(e),name+' must be discoverable by task');assert(e.facts.tasks.some(t=>t.basis==='declared'&&t.source&&t.field));assert(e.facts.bytes>0,name+' must have a verified file size');
}
assert(matches('segmentation under 5 MB').length>=4);
assert.equal(parseModelQuery('depth estimation').filters[0].value,'depth-estimation');
assert.equal(parseModelQuery('detector').filters[0].value,'object-detection');
assert.equal(parseModelQuery('detector').terms.length,0);
assert.equal(canonicalTask('image classification'),'image-classification');
const ports=(input,output)=>({nodes:[{id:0,op:'Unknown',inputs:[{tensor:'i',shape:input}],outputs:[{tensor:'o',shape:output}]}],inputs:['i'],outputs:['o']});
for(const [input,output]of [[[1,3,224,224],[1,1000]],[[1,224,224,3],[1,1001]]]){
 const graph=ports(input,output),inferred=taskEvidenceForGraph(graph);assert.equal(inferred[0].basis,'inferred');
 const declared=taskEvidenceForGraph(graph,[{task:'classification',source:'pinned-card',field:'tags'}]);
 assert.equal(declared[0].task,'image-classification');assert.equal(declared[0].declared_task,'classification');assert(declared[0].normalization);
 assert.equal(taskEvidenceForGraph(graph,[{task:'feature-extraction',source:'pinned-card'}]).length,1,'A declaration is not overwritten by a shape estimate');
}
for(const [input,output]of [[[1,3,224,224],[1,17,56,56]],[[1,null,null,3],[1,1000]],[[1,224,224,3],[2,1000]],[[1,128,3000],[1,1000]],[[1,3,224,224],[1,null]]])assert.equal(taskEvidenceForGraph(ports(input,output)).length,0,'Ambiguous task stays unknown');

assert.equal(matchModelEntry({kind:'model',title:'MobileNet classifier',facts:{declared_tasks:[]}},parseModelQuery('classification')),'unknown','A plausible name must not become a task declaration');
assert.equal(matchModelEntry({kind:'model',title:'x',facts:{declared_tasks:['text-generation']}},parseModelQuery('classification')),'no');
for(const entry of entries)for(const task of entry.facts?.declared_tasks||[])assert(entry.facts.task_evidence.some(e=>e.task===task&&e.source&&e.field));
assert.deepEqual(matches('apache int8'),matches('apache-2.0 int8'));
assert.deepEqual(matches('license:mit'),matches('mit'));
assert.deepEqual(matches('license: MIT'),matches('mit'));
assert.deepEqual(matches('under 10 MB'),matches('<10mb'));
assert.deepEqual(matches('at most 10 MiB'),matches('<=10mib'));
assert.equal(parseModelQuery('under 10 MB').filters[0].value,10000000);
assert.equal(parseModelQuery('under 10 MiB').filters[0].value,10485760);
assert(matches('int8 <5mb').some(e=>e.title==='onnxmodelzoo/mobilenetv2-12-int8'));
assert.equal(matchModelEntry({kind:'model',title:'x',license:''},parseModelQuery('license:mit')),'unknown');
assert.equal(matchModelEntry({kind:'model',title:'x',facts:{bytes:10000000}},parseModelQuery('under 10 MB')),'no');
assert.equal(matchModelEntry({kind:'model',title:'x',facts:{bytes:10000000}},parseModelQuery('at most 10 MB')),'match');
assert.deepEqual(parseModelQuery('apache int8 mobilenet').terms,['mobilenet']);
assert(matches('int8 depthwise').length>0);assert(matches('tflite int8 224x224').some(e=>e.title.includes('mobilenet')));assert.equal(matches('tflite 999x999').length,0);
assert(matches('mobilenet onnx fp32 apache-2.0').some(e=>e.title==='onnxmodelzoo/mobilenetv2-12'));
assert.equal(matches('int8 nnapi').length,0,'Unindexed runtime proof must not pass');
assert(matches('int8 <5mb').length>0,'Hash-bound sample sizes are searchable');assert(matches('int8 <5mb').every(e=>e.facts.bytes!=null&&e.facts.bytes<5e6),'Unknown sizes must not pass');
assert(entries.some(e=>matchModelEntry(e,parseModelQuery('int8 <5mb'))==='unknown'));
assert.equal(matchModelEntry({kind:'model',title:'unknown rank',facts:{inputs:[{shape:null}]}},parseModelQuery('224x224')),'unknown');
for(const [shape,term,expected]of [
 [['N',224,224,3],'1x224x224','unknown'],[[null,224,224,3],'999x999','no'],
 [['N',28,28,1],'1x224x224','no'],[[null],'224x224','no'],[[],'224x224','no'],
 [[-1,224,224,3],'1x224x224','unknown'],[[0,224,224,3],'1x224x224','no'],
 [[null,224,224,3],'224x224','match'],[null,'224x224','unknown'],
])assert.equal(matchModelEntry({kind:'model',title:'shape fixture',facts:{inputs:[{shape}]}},parseModelQuery(term)),expected,JSON.stringify({shape,term}));
const artifact=entries.find(e=>e.artifact_sha256);assert.equal(matches('sha256:'+artifact.artifact_sha256.toUpperCase())[0].id,artifact.id);
assert(matches('Q4_K_M').some(e=>e.variant?.includes('Q4_K_M')));
assert(matches('SmolLM2 Q4_K_M').some(e=>e.title.includes('SmolLM2')));
assert(matches('GGUF Q4_K_M').every(e=>e.format==='gguf'));
assert(matches(artifact.artifact_sha256.slice(0,12)).some(e=>e.id===artifact.id));
assert.equal(parseModelQuery(artifact.artifact_sha256.slice(0,12)).kind,'identity-prefix');
assert.equal(parseModelQuery(artifact.artifact_sha256.slice(0,7)).kind,'text');
assert.equal(matchModelEntry({artifact_sha256:'a'.repeat(64)},parseModelQuery('aaaaaaaa')),'match');
assert.equal(matchModelEntry({artifact_sha256:'b'.repeat(64)},parseModelQuery('aaaaaaaa')),'no');
assert.deepEqual(matches('huggingface.co/onnxmodelzoo/mobilenetv2-12'),matches('https://huggingface.co/onnxmodelzoo/mobilenetv2-12'));
assert.equal(parseModelQuery('https://huggingface.co@evil.example/a/b').kind,'unsupported');
assert.equal(parseModelQuery('https://huggingface.co/onnxmodelzoo/mobilenetv2-12').repository,'onnxmodelzoo/mobilenetv2-12');
for(const e of entries)assert(!e.structure||e.structure!==e.evidence,'Duplicate action');
const c=await read('web/search/data/catalog.json'),index=JSON.parse(gunzipSync(await readFile('web/search/data/'+c.index.file)));
const profiles=[];
for(const m of index.models.filter(m=>m.summary.graph)){const p=JSON.parse(gunzipSync(await readFile('web/search/data/'+m.profile.file)));const recomputed=graphSummary(p.graph);for(const key of Object.keys(recomputed))assert(JSON.stringify(recomputed[key])===JSON.stringify(m.summary.graph[key]),m.repository+' fingerprint drift: '+key);p.summary.graph=m.summary.graph;profiles.push(p);}
const mobile=profiles.find(p=>p.identity.repository==='google/tflite-mobilenet-v2-int8'),efficient=profiles.find(p=>p.identity.repository==='google/tflite-efficientnet-lite0-int8');
const details=explainGraphSearch(mobile.graph,efficient.graph,{basis:'family',corpus:index.graph_corpus});
const fused=observedGraphDifferences(details).find(r=>r.op==='Conv'&&r.field==='fused_activation field');assert.deepEqual(fused.query,[['NONE',36]]);
const bounded=mobile.graph.nodes.filter(n=>['CONV_2D','DEPTHWISE_CONV_2D'].includes(n.op)&&n.outputs.some(t=>t.quantization?.zeroPoint===0&&t.quantization.scale===0.023528477177023888));assert.equal(bounded.length,35);
const range=graphObservations(mobile.graph).get(0).properties.find(p=>p.field==='output code range');assert.equal(range.value,'≈ [0, 5.99976168]');assert(!range.value.includes('ReLU'));
const observedOps=mobile.graph.nodes.map(n=>({...n,...graphObservations(mobile.graph).get(n.id)}));
assert.deepEqual(summarizeOutputRanges(observedOps,'CONV_2D').counts,{zero:18,signed:18,other:0,missing:0});
assert.deepEqual(summarizeOutputRanges([{op:'X',id:0,properties:[{field:'output code range',lower:-1e-12,upper:6}]},{op:'X',id:1}], 'X').counts,{zero:0,signed:1,other:0,missing:1});
const withoutRanges=structuredClone(mobile.graph);for(const n of withoutRanges.nodes)for(const p of [...n.inputs,...n.outputs])delete p.quantization;assert.deepEqual(graphSummary(withoutRanges),graphSummary(mobile.graph),'Range annotations must not affect structural scores');
for(const patch of [{scale:0},{scale:Infinity},{scale:Number.MAX_VALUE},{zeroPoint:256},{qmax:Infinity}]){const g=structuredClone(mobile.graph);Object.assign(g.nodes[0].outputs[0].quantization,patch);assert.throws(()=>validateGraph(g),/quantization/);}
const kernel=observedGraphDifferences(details).find(r=>r.op==='DepthwiseConv'&&r.field==='kernel');
assert.deepEqual(kernel.query,[['3 × 3',17]]);assert.deepEqual(kernel.candidate,[['3 × 3',7],['5 × 5',9]]);
assert(details.rows.every(r=>!r.label.startsWith(' →')&&!r.label.endsWith('→ ')));
assert(details.rows.some(r=>r.label.startsWith('Graph input →')));
const depthwise=groupFeatureRows(details.rows.filter(r=>r.radius===2)).find(g=>g.label==='Conv → DepthwiseConv → Conv');
const variants=neighborhoodVariants(depthwise,details);
assert(variants.some(v=>v.description.includes('kernel 5 × 5')&&v.query.length===0&&v.candidate.length));
assert.equal(variants.reduce((n,v)=>n+v.query.length,0),depthwise.query);
assert.equal(variants.reduce((n,v)=>n+v.candidate.length,0),depthwise.candidate);
for(const basis of ['family','skeleton']){const stale={...index.graph_corpus,family_graph_method:'old',width_independent_method:'old'},a=profiles[0],b=profiles[1],explained=explainGraphSearch(a.graph,b.graph,{basis,corpus:stale}),metrics=compareGraphSummaries(a.summary.graph,b.summary.graph,stale),score=basis==='family'?metrics.operator_family_graph:metrics.width_independent;assert(Math.abs(explained.similarity-score.rarity_weighted_similarity)<1e-9);}
// Opposing exact variants with one display name must not falsely become agreement.
const opposed=groupFeatureRows([{key:'a',label:'Conv → Add',radius:2,query:[1,2],candidate:[3],matched:1,score_points:2},{key:'b',label:'Conv → Add',radius:2,query:[4],candidate:[5,6],matched:1,score_points:2}]);
assert.equal(opposed.length,1);assert.equal(opposed[0].query,3);assert.equal(opposed[0].candidate,3);assert.equal(opposed[0].matched,2);assert.match(featureDifferenceSummary(opposed,2),/both sides/);
for(const profile of profiles){
 const nodes=profile.graph.nodes.map(n=>({op:{index:n.id,name:n.op,domain:n.domain,output_shapes:n.outputs.map(t=>t.shape)}}));
 const producer=new Map(profile.graph.nodes.flatMap(n=>n.outputs.map(t=>[t.tensor,n.id]))),edges=profile.graph.nodes.flatMap(n=>n.inputs.filter(t=>producer.has(t.tensor)).map(t=>({from:producer.get(t.tensor),to:n.id})));
 const grouped=overviewResolutionGroups({nodes,edges},profile.scope.format);assert.deepEqual(grouped.flatMap(g=>g.nodes),nodes,'Overview conserves order and IDs');
 if(profile.identity.repository==='google/tflite-mobilenet-v2-int8')for(const size of [112,56,28,14,7])assert(grouped.some(g=>g.title===`Output resolution ${size} × ${size}`));
}
const op=(index,name,shape,domain)=>({op:{index,name,domain,output_shapes:[shape]}});
assert.equal(overviewResolutionGroups({nodes:[op(0,'Conv',[1,32,112,112])]},'onnx')[0].title,'Output resolution 112 × 112');
assert.equal(overviewResolutionGroups({nodes:[op(0,'Conv',[1,32,112,112],'custom')]},'onnx')[0].layout,null);
assert.equal(overviewResolutionGroups({nodes:[op(0,'CONV_2D',[1,null,null,32])]},'tflite')[0].layout,null);
const transposed=overviewResolutionGroups({nodes:[op(0,'CONV_2D',[1,112,112,32]),op(1,'TRANSPOSE',[1,32,112,112])],edges:[{from:0,to:1}]},'tflite');assert.equal(transposed[1].layout,null);
assert.equal(operatorFamily('CONV_2D'),operatorFamily('Conv'));assert.notEqual(operatorFamily('CONV_2D'),operatorFamily('ADD'));assert.equal(operatorFamily('DequantizeLinear'),'adapter');
if(process.argv.includes('--quick'))profiles.splice(3);
let pairs=0;
for(let i=0;i<profiles.length;i++)for(let j=i;j<profiles.length;j++){
 const a=profiles[i],b=profiles[j],score=compareGraphSummaries(a.summary.graph,b.summary.graph,index.graph_corpus);
 for(const basis of ['family','skeleton','raw']){
  const result=explainGraphSearch(a.graph,b.graph,{basis,corpus:index.graph_corpus}),metric=basis==='family'?score.operator_family_graph:basis==='skeleton'?score.width_independent:score;
  const grouped=groupFeatureRows(result.rows);
  for(const key of ['query','candidate'])assert.equal(grouped.reduce((n,g)=>n+g[key],0),result.rows.reduce((n,r)=>n+r[key].length,0));
  assert.equal(new Set(grouped.map(g=>JSON.stringify([g.radius,g.label]))).size,grouped.length);
  assert(Math.abs(grouped.reduce((n,g)=>n+g.score_points,0)-result.similarity)<1e-9);
  for(const side of ['query','candidate'])assert.deepEqual(featureRuns(result[side]).flat(),result[side],'Presentation must conserve every operator ID');
  assert(Math.abs(result.similarity-metric.rarity_weighted_similarity)<1e-9,`${basis} explanation score drift`);
  assert.equal(result.matched_features,metric.matched_nodes);assert.equal(result.query_features,metric.query_nodes);assert.equal(result.candidate_features,metric.candidate_nodes);
  assert(Math.abs(result.rows.reduce((n,r)=>n+r.score_points,0)-result.similarity)<1e-9);
  for(const row of result.rows)assert.equal(row.matched,Math.min(row.query.length,row.candidate.length));
 }
 pairs++;
}
console.log(JSON.stringify({status:'passed',pairs,metrics:3,checks:['exact identity','property evidence','unknown conditions excluded','safe HF routing','deduplicated actions','unchanged fingerprints','score contribution conservation']}));
