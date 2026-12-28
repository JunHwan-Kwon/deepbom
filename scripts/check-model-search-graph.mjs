import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {analyzeOnnxModel} from '../web/onnx.js';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {graphFromAnalysis,graphSummary,compareGraphs,compareGraphSummaries,graphCorpusStatistics} from '../web/lib/model-search-graph.js';
import {profileFromSearchFiles} from '../web/lib/model-search-io.js';
import {model,node,tensor,valueInfo,float32,nodeWithIntegerAttributes} from './onnx-proto-fixture.mjs';
const make=(reverse=false,width=1,rename='')=>model(reverse?[node('Relu',rename+'r',['x'],['h']),node('Conv',rename+'c',['h','w'],['y'])]:[node('Conv',rename+'c',['x','w'],['h']),node('Relu',rename+'r',['h'],['y'])],[tensor('w',1,[width,1,1,1],float32(Array(width).fill(-1)))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,width,2,2])],13);
const graph=b=>graphFromAnalysis(analyzeOnnxModel(b,'fixture.onnx'));
const a=graph(make()),reverse=graph(make(true)),wider=graph(make(false,2));
assert(compareGraphs(a,a).correspondence.exact_serialized_main_graph);
assert(!compareGraphs(a,reverse).correspondence.exact_serialized_main_graph);
assert(compareGraphs(a,reverse).changes.unmatched_query_edges>0);
assert(compareGraphSummaries(graphSummary(a),graphSummary(reverse)).similarity<100);
assert.equal(compareGraphSummaries(graphSummary(a),graphSummary(wider)).width_independent.similarity,100);
assert.equal(compareGraphs(a,graph(make(false,1,'renamed_'))).correspondence.exact_serialized_main_graph,true);
const withIdentity=graph(model([node('Conv','c',['x','w'],['h']),node('Identity','i',['h'],['iout']),node('Relu','r',['iout'],['y'])],[tensor('w',1,[1,1,1,1],float32([-1]))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13));
assert.equal(compareGraphs(a,withIdentity).correspondence.exact_serialized_main_graph,false);
const normalized=compareGraphs(a,withIdentity,{view:'compute_skeleton'});assert.equal(normalized.normalization.candidate.length,1);assert(normalized.correspondence.normalized_descriptor_graph_match);assert(!normalized.correspondence.exact_serialized_main_graph);
const swapped=structuredClone(a);swapped.outputs=['h'];assert(!compareGraphs(a,swapped).correspondence.exact_serialized_main_graph);
const changed=structuredClone(a);changed.nodes[0].attributes.push({name:'strides',int_values:[2,2]});assert(!compareGraphs(a,changed).correspondence.exact_serialized_main_graph);
const duplicate=structuredClone(a);duplicate.nodes[1].outputs[0].tensor='h';assert.throws(()=>compareGraphs(a,duplicate),/multiple producers/);
const stats=graphCorpusStatistics([{summary:{graph:graphSummary(a)}},{summary:{graph:graphSummary(a)}},{summary:{graph:graphSummary(reverse)}}],'test');assert.equal(stats.documents,3);assert.equal(compareGraphSummaries(graphSummary(a),graphSummary(a),stats).rarity_weighted_similarity,100);
const chain=count=>graph(model(Array.from({length:count},(_,i)=>node('Relu','r'+i,[i?'v'+i:'x'],['v'+(i+1)])),[],[valueInfo('x',1,[1,4])],[valueInfo('v'+count,1,[1,4])],13));
const repeated=compareGraphs(chain(20),chain(20));assert.equal(repeated.correspondence.paired_nodes,20);assert(repeated.correspondence.exact_serialized_main_graph);
const partial=compareGraphSummaries(graphSummary(chain(20)),graphSummary(chain(40)));assert(partial.query_coverage>partial.candidate_coverage);assert(partial.query_coverage>80);
const wasm=await initializeNumericalWasm(),bytes=readFileSync('corpus/external-review/fixtures/quant-scale-risk.tflite');
const tg=graphFromAnalysis(wasm.analyze_tflite_for_target(bytes,'sample.tflite','android_mid_a55'));assert.equal(tg.inputs[0],'tensor:0');assert.equal(tg.outputs[0],'tensor:3');assert(tg.nodes[0].attributes.spatial);
const local=await profileFromSearchFiles([new File([bytes],'local.tflite')]);assert(local.graph);assert.equal(local.identity.local,true);assert.equal(local.identity.artifact_sha256.length,64);
// Pinned real conversions must remain retrievable despite fused activations,
// missing intermediate shapes and storage-only parameter ports.
const {gunzipSync}=await import('node:zlib');
const references=JSON.parse(readFileSync('evidence/search/graph-records-2026-12-09-graph-v2.json'));
const publicGraph=name=>{const r=references.models.find(m=>m.repository==='onnxmodelzoo/'+name);return JSON.parse(gunzipSync(readFileSync(references.root+'/'+r.profile.file))).graph;};
const mobile=graphSummary(publicGraph('mobilenetv2-12')),mobileQuant=graphSummary(publicGraph('mobilenetv2-12-int8')),resnet=graphSummary(publicGraph('resnet50-v1-12')),resnetQuant=graphSummary(publicGraph('resnet50-v1-12-int8'));
const mq=compareGraphSummaries(mobile,mobileQuant).operator_family_graph,rq=compareGraphSummaries(resnet,resnetQuant).operator_family_graph;
assert(mq.similarity>90);assert(rq.similarity>90);assert(mq.similarity>compareGraphSummaries(mobile,resnet).operator_family_graph.similarity);assert(mobile.family_normalization.some(n=>n.reason.includes('activation')));
assert(!compareGraphs(publicGraph('mobilenetv2-12'),publicGraph('mobilenetv2-12-int8')).correspondence.exact_serialized_main_graph);
// Cross-format depthwise retrieval is conditional on the serialized contract.
const dw=graph(model([nodeWithIntegerAttributes('Conv','dw',['x','w'],['y'],{group:2})],[tensor('w',1,[2,1,1,1],float32([1,1]))],[valueInfo('x',1,[1,2,4,4])],[valueInfo('y',1,[1,2,4,4])],13));
assert(graphSummary(dw).family_normalization.some(n=>n.reason.startsWith('depthwise family')));
const unknownChannels=structuredClone(dw);unknownChannels.nodes[0].inputs[0].shape[1]=null;
assert(!graphSummary(unknownChannels).family_normalization.some(n=>n.reason.startsWith('depthwise family')));
const grouped=structuredClone(dw);grouped.nodes[0].inputs[0].shape[1]=4;grouped.nodes[0].inputs[1].shape[1]=2;
assert(!graphSummary(grouped).family_normalization.some(n=>n.reason.startsWith('depthwise family')));
const invalidOutput=structuredClone(dw);invalidOutput.nodes[0].inputs[1].shape[0]=3;
assert(!graphSummary(invalidOutput).family_normalization.some(n=>n.reason.startsWith('depthwise family')));
const tfliteMobile=await profileFromSearchFiles([new File([readFileSync('web/samples/mobilenet_v2_1.0_224_quant.tflite')],'mobilenet.tflite')]);
const crossMobile=compareGraphSummaries(graphSummary(tfliteMobile.graph),mobile).operator_family_graph;
const crossResnet=compareGraphSummaries(graphSummary(tfliteMobile.graph),resnet).operator_family_graph;
assert(crossMobile.similarity>crossResnet.similarity);assert(crossMobile.similarity<100);

// Retrieval must survive real conversion changes without weakening lineage alignment.
for(const [left,right]of [[mobile,mobileQuant],[resnet,resnetQuant]]){
 const result=compareGraphSummaries(left,right).width_independent;
 assert(result.similarity>85);assert.equal(result.method,'deepbom.compute_neighborhoods.v5');
 assert.equal(compareGraphSummaries(left,left).width_independent.similarity,100);
 const legacy={...right};delete legacy.width_independent_method;
 assert.equal(compareGraphSummaries(left,legacy).width_independent.status,'not_assessed');
}
assert(compareGraphSummaries(mobile,mobileQuant).width_independent.similarity>compareGraphSummaries(mobile,resnet).width_independent.similarity);
const alteredStride=structuredClone(publicGraph('mobilenetv2-12'));
for(const n of alteredStride.nodes)if(n.op==='Conv')for(const a of n.attributes)if(a.name==='strides')a.int_values=[3,3];
assert(compareGraphSummaries(mobile,graphSummary(alteredStride)).width_independent.similarity<80);
const permuted=structuredClone(publicGraph('mobilenetv2-12'));
for(const n of permuted.nodes){n.name='renamed_'+n.id;n.attributes.reverse();for(const t of [...n.inputs,...n.outputs])t.tensor='alias_'+t.tensor;}
permuted.inputs=permuted.inputs.map(x=>'alias_'+x);permuted.outputs=permuted.outputs.map(x=>'alias_'+x);
assert.equal(compareGraphSummaries(mobile,graphSummary(permuted)).width_independent.similarity,100);

const custom=structuredClone(dw);custom.nodes[0].domain='vendor.custom';
const customGroup=structuredClone(custom);customGroup.nodes[0].attributes.find(a=>a.name==='group').int_value=4;
assert(compareGraphSummaries(graphSummary(custom),graphSummary(customGroup)).width_independent.similarity<100);

// Standards-based padding equivalence, distinct spatial semantics, and real
// cross-format retrieval must coexist; strict graph alignment is unchanged.
const isolated=(g,n)=>({...g,nodes:[structuredClone(n)],inputs:n.inputs.filter(t=>!t.initializer).map(t=>t.tensor),outputs:n.outputs.map(t=>t.tensor)});
const onnxConv=isolated(publicGraph('mobilenetv2-12'),publicGraph('mobilenetv2-12').nodes[0]);
const liteConv=isolated(tfliteMobile.graph,tfliteMobile.graph.nodes[0]);
const metric=(a,b)=>compareGraphSummaries(graphSummary(a),graphSummary(b)).width_independent.similarity;
const explicit=structuredClone(onnxConv);explicit.nodes[0].attributes.find(a=>a.name==='pads').int_values=[0,0,1,1];
assert.equal(metric(explicit,liteConv),100,'TFLite SAME_UPPER resolves to asymmetric ONNX pads');
assert.equal(metric(onnxConv,liteConv),0,'Real [1,1,1,1] padding differs from SAME for stride 2');
const auto=structuredClone(explicit);auto.nodes[0].attributes=auto.nodes[0].attributes.filter(a=>a.name!=='pads');auto.nodes[0].attributes.push({name:'auto_pad',string_value:'SAME_UPPER'});
assert.equal(metric(auto,liteConv),100);
const lower=structuredClone(auto);lower.nodes[0].attributes.find(a=>a.name==='auto_pad').string_value='SAME_LOWER';assert.equal(metric(lower,liteConv),0);
const unknown=structuredClone(liteConv);unknown.nodes[0].inputs[0].shape[1]=null;assert.equal(metric(explicit,unknown),0,'Unknown spatial size must not invent padding');
const resized=structuredClone(liteConv);resized.nodes[0].inputs[0].shape[3]=12;resized.nodes[0].inputs[1].shape[0]=16;resized.nodes[0].inputs[1].shape[3]=12;resized.nodes[0].outputs[0].shape[3]=16;assert.equal(metric(liteConv,resized),100,'Channel width omitted');
const dilated=structuredClone(liteConv);dilated.nodes[0].attributes.spatial.dilations=[2,2];assert(metric(liteConv,dilated)<100);
const crossCompute=compareGraphSummaries(graphSummary(tfliteMobile.graph),mobile).width_independent;
assert(crossCompute.similarity>25,'Real cross-format MobileNet retains shared geometry');
assert(crossCompute.similarity<100,'Different classifier and padding are retained');
assert(!compareGraphs(tfliteMobile.graph,publicGraph('mobilenetv2-12')).correspondence.exact_serialized_main_graph);

const conflicting=structuredClone(auto);conflicting.nodes[0].attributes.push({name:'pads',int_values:[1,1,1,1]});assert(metric(conflicting,liteConv)<100,'Invalid conflicting padding is not normalized away');

// Retrieval ignores only documented commutative ports; strict records keep order.
for(const op of ['Add','Mul','Sub','Div']){
 const g=graph(model([node('Conv','c',['x','w'],['h']),node(op,'a',['x','h'],['y'])],[tensor('w',1,[1,1,1,1],float32([1]))],[valueInfo('x',1,[1,1,2,2])],[valueInfo('y',1,[1,1,2,2])],13)),r=structuredClone(g);r.nodes[1].inputs.reverse();
 assert.equal(metric(g,r)===100,['Add','Mul'].includes(op));assert(!compareGraphs(g,r).correspondence.exact_serialized_main_graph);
 const custom=structuredClone(g),swapped=structuredClone(r);custom.nodes[1].domain=swapped.nodes[1].domain='vendor';assert(metric(custom,swapped)<100);
}
for(const q of [mobile,mobileQuant])assert(compareGraphSummaries(graphSummary(tfliteMobile.graph),q).width_independent.similarity>60);
const catalog=JSON.parse(readFileSync('web/search/data/catalog.json')),index=JSON.parse(gunzipSync(readFileSync('web/search/data/'+catalog.index.file))),query=index.models.find(m=>m.repository==='google/tflite-mobilenet-v2-int8');
const ranked=index.models.filter(m=>m.id!==query.id&&m.summary.graph).map(m=>({name:m.repository,score:compareGraphSummaries(query.summary.graph,m.summary.graph,index.graph_corpus).width_independent.rarity_weighted_similarity})).sort((a,b)=>b.score-a.score);
assert.deepEqual(ranked.slice(0,3).map(r=>r.name),['imacdonald/mobilenet_v2_1.0_224-tflite','onnxmodelzoo/mobilenetv2-12','onnxmodelzoo/mobilenetv2-12-int8']);
assert.equal(compareGraphSummaries(mobile,{...mobile,width_independent_method:'deepbom.compute_neighborhoods.v3'}).width_independent.status,'not_assessed');

const {integerComputeGraph}=await import('../web/lib/model-search-integer.js');
const profileFor=m=>JSON.parse(gunzipSync(readFileSync('web/search/data/'+m.profile.file))).graph;
for(const repo of ['onnx-community/yolov10n','onnx-community/whisper-tiny']){
 const models=index.models.filter(m=>m.repository===repo),fp=models.find(m=>/\/(?:encoder_)?model.onnx$/.test(m.evidence.source_descriptor.path)),int=models.find(m=>m.evidence.source_descriptor.path.endsWith('_int8.onnx'));
 const a=profileFor(fp),b=profileFor(int),original=JSON.stringify(b),normalized=integerComputeGraph(b);
 assert.equal(metric(a,b),100,repo);assert(!compareGraphs(a,b).correspondence.exact_serialized_main_graph);assert.equal(JSON.stringify(b),original,'Retrieval leaves raw evidence untouched');
 assert(normalized.ledger.some(n=>n.corridor));
 const n=b.nodes.find(n=>n.op==='ConvInteger'||n.op==='MatMulInteger'),entry=normalized.ledger.find(r=>r.node===n.id&&r.corridor);
 for(const change of [g=>g.nodes.find(x=>x.id===n.id).domain='vendor',g=>g.nodes.find(x=>x.id===n.id).inputs[2].tensor='wrong-zero-point',g=>g.nodes.find(x=>x.id===entry.corridor[0]).attributes.find(a=>a.name==='to').int_value=11,g=>g.outputs.push(n.outputs[0].tensor)]){const g=structuredClone(b);change(g);assert(!integerComputeGraph(g).ledger.some(x=>x.node===n.id&&x.corridor),'Unsupported or shared integer boundary stays in the graph');}
 const ranked=index.models.filter(m=>m.id!==int.id&&m.summary.graph).map(m=>({m,score:compareGraphSummaries(int.summary.graph,m.summary.graph,index.graph_corpus).width_independent.rarity_weighted_similarity})).filter(x=>Number.isFinite(x.score)).sort((a,b)=>b.score-a.score);
 assert.equal(ranked[0].m.repository,repo,'Original family ranks first');
 console.log(repo+' dynamic INT8: 100% compute-neighborhood overlap; strict graph remains different.');
}
const {taskEvidenceForGraph}=await import('../web/lib/model-task.js'),camus=profileFor(index.models.find(m=>m.repository.includes('camus')));
assert.equal(taskEvidenceForGraph(camus)[0]?.task,'image-segmentation');assert.equal(taskEvidenceForGraph(camus)[0]?.basis,'inferred');
for(const change of [g=>g.nodes.find(n=>n.op==='Softmax').op='Identity',g=>g.nodes.find(n=>n.op==='Softmax').attributes[0].int_value=2,g=>g.nodes.find(n=>n.op==='Softmax').domain='vendor']){const g=structuredClone(camus);change(g);assert.equal(taskEvidenceForGraph(g).length,0,'Shape alone does not establish segmentation');}

// Conversion correspondence is a separate review hypothesis, not the strict score.
const {orderedGraphDiff,orderedPairs}=await import('../web/lib/model-ordered-diff.js');
const converted=index.models.find(m=>m.repository==='imacdonald/mobilenet_v2_1.0_224-tflite');
const before=profileFor(converted),after=profileFor(query),saved=JSON.stringify([before,after]),diff=orderedGraphDiff(before,after);
assert.equal(diff.coverage.paired,65);assert.equal(diff.coverage.paired_tensors,173);
assert.equal(diff.coverage.query_only,1);assert.equal(diff.coverage.candidate_only,0);
assert.equal(new Set(diff.rows.filter(r=>r.query&&r.candidate).map(r=>r.candidate.id)).size,65);
assert.equal(diff.rows.filter(r=>r.query?.attributes.fused_activation!==r.candidate?.attributes.fused_activation&&r.query&&r.candidate).length,35);
assert(diff.tensors.some(t=>t.query?.dtype==='FLOAT32'&&t.candidate?.dtype==='UINT8'));
assert.equal(JSON.stringify([before,after]),saved,'Pairing does not rewrite original graph evidence');
assert.equal(orderedGraphDiff(before,before).coverage.changed,0);
assert.equal(orderedPairs([1,2],[1,2],()=>1,{maxCells:8}),null,'Bound quadratic memory');
const wrong=structuredClone(before);for(const n of wrong.nodes)n.domain='different.vendor';
assert.equal(orderedGraphDiff(before,wrong).coverage.paired,0,'Do not alias custom operator domains');
const {anchoredParameterPairs}=await import('../web/lib/model-ordered-diff.js');
const {comparisonPreflight,comparisonProcedurePlan}=await import('../web/lib/comparison-procedures.js');
assert.equal(anchoredParameterPairs(before,after).size,107);
assert.equal(diff.rows.filter(r=>r.change_category==='precision').length,30);
assert.equal(diff.rows.filter(r=>r.change_category==='activation').length,35);
assert.equal(diff.rows.filter(r=>r.change_category==='structure').length,0);
const fork=structuredClone(before);fork.nodes.push({...structuredClone(fork.nodes[0]),id:999,outputs:fork.nodes[0].outputs.map(t=>({...t,tensor:'ambiguous:'+t.tensor}))});
assert.equal(anchoredParameterPairs(before,fork).size,0,'Identical sibling branches cannot be assigned by array position');
const changedInput=structuredClone(before);changedInput.nodes[0].inputs[0].shape=[1,28,28,1];assert.equal(anchoredParameterPairs(changedInput,after).size,0);
const changedStride=structuredClone(before);changedStride.nodes[0].attributes.spatial.strides=[1,1];assert.equal(anchoredParameterPairs(changedStride,after).size,0);
const reordered=structuredClone(after);reordered.nodes.reverse();assert.equal(anchoredParameterPairs(before,reordered).size,107,'Bindings follow edges, not serialized order');
const shared=structuredClone(after);shared.nodes.push({...structuredClone(shared.nodes[0]),id:999,op:'CUSTOM_USE',outputs:[],inputs:[shared.nodes[0].inputs[1]]});assert.equal(anchoredParameterPairs(before,shared).size,106,'Unpaired consumers prevent a shared constant from being bound');
const {verifyWeightLineage}=await import('../web/lib/weight-lineage.js');
const ba=wasm.analyze_tflite_for_target(bytes,'a.tflite','android_mid_a55'),ca=structuredClone(ba);for(const t of ca.tensors)t.name='renamed:'+t.name;
const receipt=await verifyWeightLineage({baselineSource:bytes,candidateSource:bytes,baselineAnalysis:ba,candidateAnalysis:ca});assert.equal(receipt.status,'consistent');assert.equal(receipt.coverage.unmatched,0);assert(receipt.parameter_coverage.weight.total>0);assert(receipt.tensors.every(t=>t.matching_basis==='unique_input_anchored_graph_ports'));
assert.equal(comparisonPreflight(ba,ca).warnings.length,0);
const other=structuredClone(ca);other.inputs[0].shape=[1,28,28,1];for(const op of other.ops)op.name='RESHAPE';assert(comparisonPreflight(ba,other).warnings.some(w=>w.includes('Little recorded compute')));assert(comparisonPreflight(ba,other).warnings.some(w=>w.includes('input')));
console.log('Graph search and comparison passed.');
assert(!comparisonProcedurePlan({}, {format:'tflite',tensors:[{dtype:'UINT8'}]}).methods.includes('symmetric_int8_range'));
assert.equal(comparisonPreflight(...['fp32','int8'].map(n=>analyzeOnnxModel(readFileSync('skills/deepbom-model-evidence/examples/'+n+'.onnx'),n))).compute_overlap,100);
