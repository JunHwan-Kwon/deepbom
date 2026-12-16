import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {findingReferences} from '../web/lib/findings-viewer.js';
import {parseModelQuery,matchModelEntry} from '../web/lib/model-query.js';
import {explainGraphSearch,compareGraphSummaries,graphSummary} from '../web/lib/model-search-graph.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
assert.deepEqual(findingReferences({op_index:null,tensor_index:null},{operators:[{index:0}],tensors:[{index:0}]}),{opIndices:[],tensorIndices:[]});
assert.equal(parseModelQuery('int8').filters[0].label,'8-bit integer storage present (INT8 or UINT8)');
const entries=(await read('web/data/discovery.json')).entries;
const matches=q=>entries.filter(e=>matchModelEntry(e,parseModelQuery(q))==='match');
assert(matches('int8 depthwise').length>0);assert(matches('tflite int8 224x224').some(e=>e.title.includes('mobilenet')));assert.equal(matches('tflite 999x999').length,0);
assert(matches('mobilenet onnx fp32 apache-2.0').some(e=>e.title==='onnxmodelzoo/mobilenetv2-12'));
assert.equal(matches('int8 nnapi').length,0,'Unindexed runtime proof must not pass');
assert(matches('int8 <5mb').length>0,'Hash-bound sample sizes are searchable');assert(matches('int8 <5mb').every(e=>e.facts.bytes!=null&&e.facts.bytes<5e6),'Unknown sizes must not pass');
assert(entries.some(e=>matchModelEntry(e,parseModelQuery('int8 <5mb'))==='unknown'));
const artifact=entries.find(e=>e.artifact_sha256);assert.equal(matches('sha256:'+artifact.artifact_sha256.toUpperCase())[0].id,artifact.id);
assert.equal(parseModelQuery('https://huggingface.co@evil.example/a/b').kind,'unsupported');
assert.equal(parseModelQuery('https://huggingface.co/onnxmodelzoo/mobilenetv2-12').repository,'onnxmodelzoo/mobilenetv2-12');
for(const e of entries)assert(!e.structure||e.structure!==e.evidence,'Duplicate action');
const c=await read('web/search/data/catalog.json'),index=JSON.parse(gunzipSync(await readFile('web/search/data/'+c.index.file)));
const profiles=[];
for(const m of index.models.filter(m=>m.summary.graph)){const p=JSON.parse(gunzipSync(await readFile('web/search/data/'+m.profile.file)));const recomputed=graphSummary(p.graph);for(const key of Object.keys(recomputed))assert(JSON.stringify(recomputed[key])===JSON.stringify(m.summary.graph[key]),m.repository+' fingerprint drift: '+key);p.summary.graph=m.summary.graph;profiles.push(p);}
for(const basis of ['family','skeleton']){const stale={...index.graph_corpus,family_graph_method:'old',width_independent_method:'old'},a=profiles[0],b=profiles[1],explained=explainGraphSearch(a.graph,b.graph,{basis,corpus:stale}),metrics=compareGraphSummaries(a.summary.graph,b.summary.graph,stale),score=basis==='family'?metrics.operator_family_graph:metrics.width_independent;assert(Math.abs(explained.similarity-score.rarity_weighted_similarity)<1e-9);}
if(process.argv.includes('--quick'))profiles.splice(3);
let pairs=0;
for(let i=0;i<profiles.length;i++)for(let j=i;j<profiles.length;j++){
 const a=profiles[i],b=profiles[j],score=compareGraphSummaries(a.summary.graph,b.summary.graph,index.graph_corpus);
 for(const basis of ['family','skeleton','raw']){
  const result=explainGraphSearch(a.graph,b.graph,{basis,corpus:index.graph_corpus}),metric=basis==='family'?score.operator_family_graph:basis==='skeleton'?score.width_independent:score;
  assert(Math.abs(result.similarity-metric.rarity_weighted_similarity)<1e-9,`${basis} explanation score drift`);
  assert.equal(result.matched_features,metric.matched_nodes);assert.equal(result.query_features,metric.query_nodes);assert.equal(result.candidate_features,metric.candidate_nodes);
  assert(Math.abs(result.rows.reduce((n,r)=>n+r.score_points,0)-result.similarity)<1e-9);
  for(const row of result.rows)assert.equal(row.matched,Math.min(row.query.length,row.candidate.length));
 }
 pairs++;
}
console.log(JSON.stringify({status:'passed',pairs,metrics:3,checks:['exact identity','property evidence','unknown conditions excluded','safe HF routing','deduplicated actions','unchanged fingerprints','score contribution conservation']}));
