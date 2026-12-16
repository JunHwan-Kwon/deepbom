import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {relationshipData,receiptTotals,receiptOutcome,cliStatusCode} from '../web/lib/model-relationships.js';
const catalog=JSON.parse(await readFile('web/search/data/catalog.json'));
const {models}=JSON.parse(gunzipSync(await readFile('web/search/data/'+catalog.index.file)));
const map=relationshipData({models});
assert(map.edges.filter(e=>e.kind==='arithmetic').length>=3);
assert(!map.stages.some(([id])=>id==='local'));
assert.equal(map.edges.filter(e=>e.kind==='declared').length,0);
for(const e of map.edges){
 assert(e.receipts.every(p=>p.parent.artifact_sha256===e.from&&p.child.artifact_sha256===e.to));
 assert.equal(new Set(e.receipts.map(p=>p.receipt_sha256)).size,e.receipts.length,'No duplicate hypothesis from its two endpoint records');
 for(const p of e.receipts){const t=receiptTotals(p);assert(t.matched+t.outOfBound+t.unassessed===t.total);assert.equal(t.unmatchedReference,p.coverage.unmatched_baseline.length);assert.equal(p.process_exit_code,undefined);}
}
assert(map.edges.some(e=>e.mixed&&e.label.includes('Mixed outcomes')));
assert.equal(receiptTotals({parameter_coverage:{}}).unmatchedReference,null,'Unknown reference coverage is not zero');
assert.equal(cliStatusCode('incomplete'),3);assert.equal(cliStatusCode('unknown'),null);
const pair=map.edges.find(e=>e.mixed),parent=models.find(m=>m.artifact_sha256===pair.from),child=models.find(m=>m.artifact_sha256===pair.to);
const query={identity:{local:true,artifact_sha256:pair.to,label:'private.tflite'}};
const local=relationshipData({models,query,ranked:new Map([[parent.id,{}]]),scoreOf:()=>({value:96,label:'Structure only'})});
assert.equal(local.nodes.filter(n=>n.stage==='local').length,1);assert.equal(local.nodes.find(n=>n.stage==='local').modelId,null);
assert(local.edges.some(e=>e.kind==='structure'));assert(local.edges.some(e=>e.kind==='arithmetic'));
const fixture=structuredClone(child);fixture.hub.base_models=[parent.repository];
const declaration=relationshipData({models:[parent,fixture],queryId:fixture.id,query:{identity:fixture}});
const edge=declaration.edges.find(e=>e.kind==='declared');assert(edge);
const unbound=declaration.nodes.find(n=>n.key===edge.from);assert.equal(unbound.sha256,null,'Repository parent declaration must not be silently bound to an indexed file');assert.equal(unbound.revision,null);
console.log('Relationship roles, mixed hypotheses, exact file binding, directional coverage, declaration boundaries and unknown exit status passed.');

const completeWithGap=map.edges.flatMap(e=>e.receipts).find(p=>{const t=receiptTotals(p);return t.total===108&&t.matched===108&&t.unmatchedReference===70;});
assert(completeWithGap);
assert.equal(receiptOutcome(completeWithGap),'Paired values agree · 70 reference tensors not paired');
assert.match(receiptOutcome({parameter_coverage:{},status:'not_assessed'}),/Comparison incomplete.*coverage not recorded/);
assert.match(receiptOutcome(map.edges.flatMap(e=>e.receipts).find(p=>p.status==='mismatch')),/disagree/);
assert(!receiptOutcome(completeWithGap).includes('CLI'));

const top=models.filter(m=>m.artifact_sha256&&m.id!==child.id).slice(0,6);
const ranked=new Map([[child.id,{value:100}],...top.map((m,i)=>[m.id,{value:90-i}])]);
const neighbors=relationshipData({models,query,ranked,scoreOf:r=>({...r,label:'Structure',comparable:'graph'})});
assert.equal(neighbors.edges.filter(e=>e.kind==='structure').length,5,'Identical artifact does not consume a neighbor slot');
assert(!neighbors.edges.some(e=>e.kind==='structure'&&e.from===e.to));
assert.equal(relationshipData({models,query,ranked:new Map(top.map(m=>[m.id,{value:0}])),scoreOf:r=>r}).edges.filter(e=>e.kind==='structure').length,0);
