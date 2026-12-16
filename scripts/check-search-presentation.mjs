import assert from 'node:assert/strict';
import {searchScore,pairReceipts,comparisonListState} from '../web/lib/search-presentation.js';
import {findingDisplayGroup} from '../web/lib/findings-viewer.js';
const comparison={structure:{similarity:2.19},graph_similarity:{similarity:0,rarity_weighted_similarity:0,operator_family_graph:{similarity:97,rarity_weighted_similarity:96.2},width_independent:{similarity:45}}};
assert.equal(searchScore(comparison).value,96.2);assert.equal(searchScore(comparison,'raw').value,0);assert.equal(searchScore(comparison,'skeleton').value,45);assert.equal(searchScore(comparison,'tensor').value,2.19);
assert.equal(searchScore({structure:{similarity:0}}).value,0);assert.equal(searchScore({structure:{similarity:NaN}}).value,null);assert.equal(searchScore({structure:{similarity:99}},'raw').value,null);
assert.equal(searchScore(comparison,'tensor').comparable,'tensor');
const a='a'.repeat(64),b='b'.repeat(64),c='c'.repeat(64),pair={receipt_sha256:'1'.repeat(64),parent:{artifact_sha256:a},child:{artifact_sha256:b},status:'mismatch'};
const models=[{pair_evidence:[pair]},{pair_evidence:[pair,{...pair,receipt_sha256:'2'.repeat(64),child:{artifact_sha256:c}}]}];
assert.deepEqual(pairReceipts(models,{artifact_sha256:a},{artifact_sha256:b}),[pair]);assert.deepEqual(pairReceipts(models,{artifact_sha256:b},{artifact_sha256:a}),[pair]);assert.deepEqual(pairReceipts(models,{repository:'same name'},{artifact_sha256:b}),[]);assert.deepEqual(pairReceipts(models,{artifact_sha256:a},{artifact_sha256:'d'.repeat(64)}),[]);
assert.equal(findingDisplayGroup({id:'EA-IOC-0001',finding_kind:'artifact_defect'}),'action');
assert.equal(findingDisplayGroup({id:'EA-LIN-0001',finding_kind:'evidence_gap',severity:'high'}),'context');
assert.equal(findingDisplayGroup({finding_kind:'caution',severity:'informational'}),'detail');
assert.equal(findingDisplayGroup({finding_kind:'caution',severity:'medium'}),'action');
console.log('Search score definitions, zero/unknown separation, exact pair binding and receipt deduplication passed.');

// Real catalog regression: strict zeros are measured, not absent evidence.
const {readFileSync}=await import('node:fs');const {gunzipSync}=await import('node:zlib');
const {compareSearchSummaries}=await import('../web/lib/model-search.js');
const {matchesModelQuery,suggestModelQueries}=await import('../web/lib/model-query.js');
const catalog=JSON.parse(readFileSync('web/search/data/catalog.json'));
const index=JSON.parse(gunzipSync(readFileSync('web/search/data/'+catalog.index.file)));
const mobile=index.models.find(m=>m.repository==='google/tflite-mobilenet-v2-int8');
const efficient=index.models.find(m=>m.repository==='google/tflite-efficientnet-lite0-int8');
const real=compareSearchSummaries(mobile.summary,efficient.summary,index.graph_corpus);
assert(searchScore(real).value>80);
for(const basis of ['raw','tensor']){
 assert.equal(searchScore(real,basis).value,0);assert.match(searchScore(real,basis).reason,/No shared/);
 assert.equal(searchScore(compareSearchSummaries(mobile.summary,mobile.summary),basis).value,100);
}
assert(searchScore(real,'skeleton').value>35);assert(searchScore(real,'skeleton').value<90);
assert.equal(searchScore(compareSearchSummaries(mobile.summary,mobile.summary),'skeleton').value,100);
for(const basis of ['raw','skeleton','tensor'])assert.equal(searchScore(null,basis).value,null);
assert.equal(searchScore({structure:{similarity:0,query_tensors:0,candidate_tensors:15}},'tensor').value,null);
assert.equal(searchScore({graph_similarity:{similarity:0,query_nodes:0,candidate_nodes:20}},'raw').value,null);
assert(matchesModelQuery('Qwen/Qwen3-8B-Instruct','Qwen3 8B'));
assert(matchesModelQuery('Qwen/Qwen3-8B-Instruct','qwen instruct'));
assert(!matchesModelQuery('Qwen/Qwen3-0.8B','8b'));
assert(!matchesModelQuery('Qwen/Qwen3-18B','8b'));
assert(matchesModelQuery('Qwen/Qwen3-0.8B','0.8B'));
assert(matchesModelQuery('Qwen/Qwen3-8B-Instruct','Ｑｗｅｎ３ ８Ｂ'));
console.log('Real TFLite strict/family/self comparisons, missing evidence and word/parameter-size queries passed.');

const suggestions=suggestModelQueries([{title:'Qwen/Qwen3.5-0.8B'},{title:'Qwen/Qwen3.8-27B'},{title:'google/bert-base'}],'Qwen3 8B');
assert.equal(suggestions.length,2);assert(suggestions.every(s=>s.startsWith('Qwen/')));
assert.deepEqual(suggestModelQueries([{title:'Qwen/Qwen3.5-0.8B'}],'8b'),[]);
assert(!matchesModelQuery('Qwen/Qwen3.5-0.8B','Qwen3 8B'));

assert.equal(comparisonListState([comparison], 'raw').state,'no_overlap');
assert.equal(comparisonListState([null], 'raw').state,'not_assessed');
assert.equal(comparisonListState([comparison,null], 'raw').assessed,1);
assert.equal(comparisonListState([comparison], 'family').state,'ranked');
assert.equal(comparisonListState([], 'raw').state,'empty');
const variants=['mobilenet','mobilenetv2-12','mobilenetv2-12-int8','tflite-mobilenet-v2-int8'].map(title=>({title}));
assert.equal(suggestModelQueries(variants,'mobilnet',10).length,4);
assert.equal(suggestModelQueries(variants,'mobilnet').length,3);
assert.deepEqual(suggestModelQueries([{title:'EfficientNet-Lite0'}],'mobilnet'),[]);
assert.equal(searchScore(comparison,'skeleton').label,'Width-independent compute skeleton');
console.log('Empty similarity ranking and typo suggestions cover all four MobileNet names.');
