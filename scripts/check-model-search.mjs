import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {buildSearchProfile,compareSearchProfiles,compareSearchSummaries,scoreImpact,rankSearch,tensorCoordinate,validateSearchProfile} from '../web/lib/model-search.js';
import {decodeSearchAsset,profileFromSearchDocument,profileFromSearchFiles,searchDigest,fetchSearchAsset} from '../web/lib/model-search-io.js';
import {encodeEvidenceBlock,attachExtendedEvidence,EXTENDED_EVIDENCE_SCHEMA} from '../web/lib/bom-variants.js';
const tensor=(name,shape=[2,3],dtype='F32',payload_sha256=null)=>({name,shape,dtype,payload_sha256});
const profile=tensors=>buildSearchProfile({tensors});
const a=profile([tensor('model.layers.0.self_attn.q_proj.weight'),tensor('model.layers.1.self_attn.q_proj.weight')]);
const b=profile([tensor('model.layers.0.self_attn.q_proj.weight')]);
const claimed=structuredClone(a);claimed.scope.weight_lineage={status:'consistent',origin:'local_paired_verification',receipt_sha256:'a'.repeat(64)};
const importedClaim=await profileFromSearchDocument(claimed);assert.equal(importedClaim.scope.weight_lineage,undefined);assert.equal(importedClaim.scope.supplied_weight_lineage_claim.status,'consistent');assert.equal(importedClaim.scope.source,'local_import_unverified');
const c=compareSearchProfiles(a,b);
assert.equal(c.structure.similarity,66.6666);assert.equal(c.structure.query_coverage,50);assert.equal(c.structure.candidate_coverage,100);assert.equal(c.structure.matched_elements,'6');assert.equal(c.structure.element_similarity,66.6666);assert.equal(c.rows.length,2);
assert.equal(compareSearchProfiles(a,a).structure.similarity,100);assert.equal(compareSearchProfiles(b,a).structure.similarity,c.structure.similarity);
const shifted=profile([tensor('model.layers.7.self_attn.q_proj.weight')]);assert.equal(compareSearchProfiles(b,shifted).structure.similarity,100);assert.equal(compareSearchProfiles(b,shifted).positions.similarity,0);
const renamed=profile([tensor('something_else')]);assert.equal(compareSearchProfiles(b,renamed).structure.similarity,0);assert.equal(compareSearchProfiles(b,renamed).shapes.similarity,100);
const dtype=profile([tensor('model.layers.0.self_attn.q_proj.weight',[2,3],'I8')]);assert.equal(compareSearchProfiles(b,dtype).structure.similarity,100);assert.equal(compareSearchProfiles(b,dtype).storage.similarity,0);
assert.equal(tensorCoordinate('model.layers.2.self_attn.q_proj.weight').path,tensorCoordinate('blk.2.attn_q.weight').path);assert.notEqual(tensorCoordinate('vision_model.layers.0.attn.q_proj.weight').path,tensorCoordinate('model.layers.0.attn.q_proj.weight').path);
const h='a'.repeat(64),other='b'.repeat(64),hashed=profile([tensor('x',[2],'F32',h)]);
assert.equal(compareSearchProfiles(hashed,hashed).payload.equal_tensors,1);
assert.equal(compareSearchProfiles(hashed,profile([tensor('x',[2],'F32',other)])).payload.different_tensors,1);
assert.equal(compareSearchProfiles(hashed,profile([tensor('x',[2],'I32',h)])).payload.compared_tensors,0);
assert.equal(compareSearchProfiles(hashed,profile([tensor('x',[3],'F32',h)])).payload.compared_tensors,0);
assert.equal(compareSearchProfiles(hashed,profile([tensor('x',[2])])).payload.equality_percent,null);
const zero=profile([{...tensor('x',[2],'F32',h),constant:true}]);assert.equal(compareSearchProfiles(zero,zero).payload.equal_tensors,1);assert.equal(compareSearchProfiles(zero,zero).payload.not_known_constant_compared,0);
const unknown=profile([tensor('x',[2],'UNKNOWN',h)]);assert.equal(compareSearchProfiles(unknown,unknown).storage.similarity,0);assert.equal(compareSearchProfiles(unknown,unknown).payload.compared_tensors,0);
const duplicated=profile([tensor('x'),tensor('x')]);assert.equal(compareSearchProfiles(duplicated,profile([tensor('x')])).positions.matched_tensors,1);
const counts=profile([tensor('huge',[9007199254740991,9007199254740991]),tensor('scalar',[]),tensor('empty',[0,3]),tensor('dynamic',[null]),{shape:[2]}]);
assert.equal(counts.summary.elements,String(9007199254740991n**2n+1n));assert.equal(counts.summary.excluded_tensor_count,2);assert.equal(validateSearchProfile(counts).summary.excluded_tensor_count,2);
assert.equal(compareSearchProfiles(counts,counts).structure.similarity,100);assert.equal(compareSearchProfiles(profile([tensor('empty',[0])]),profile([tensor('empty',[0])])).structure.element_similarity,null);
assert.throws(()=>profile([tensor('dynamic',[-1])]),/No tensors/);assert.throws(()=>profile([tensor('x',[2],'x'.repeat(129))]),/dtype/);
const imported={...a,summary:{...a.summary,tensor_count:999}};assert.equal(validateSearchProfile(imported).summary.tensor_count,2);
const model=(id,p,base=[])=>({id,repository:id,summary:p.summary,hub:{base_models:base,downloads:10,likes:1}});
const models=[model('A/source',a),model('A/variant',a),model('B/same',a,['A/source']),model('C/unrelated',renamed)];
const impact=scoreImpact(models),source=impact.find(m=>m.id==='A/source');assert.equal(source.score,50);assert.equal(source.structurally_related_publishers,1);assert.equal(source.compared_publishers,2);assert.equal(source.declared_children,1);
assert.equal(scoreImpact([...models,model('B/copy',a)]).find(m=>m.id==='A/source').score,50);
assert.equal(scoreImpact(models.map(m=>({...m,hub:{...m.hub,downloads:100000000,likes:1000000}}))).find(m=>m.id==='A/source').score,50);
assert.equal(scoreImpact([model('A/one',a),model('A/two',a)])[0].score,null);assert.throws(()=>scoreImpact(models,{threshold:101}));assert.equal(rankSearch(b.summary,[model('Z/wrong',renamed),model('A/right',a)])[0].id,'A/right');
const artifact={schema:'deepbom.artifact_ir.v2',storage_topology:{objects:[tensor('local',[2],'F32',h)]}};
const local=await profileFromSearchDocument(artifact,{filename:'private.json'});assert(local.identity.local);assert.equal(local.scope.source,'local_import_unverified');assert.equal(local.summary.payload_hash_count,1);
await assert.rejects(()=>profileFromSearchDocument({bomFormat:'CycloneDX',components:[]}),/exactly one/);
const block=await encodeEvidenceBlock({analysis:{tensors:[tensor('w')]}});
const extended=attachExtendedEvidence({bomFormat:'CycloneDX'},{schema:EXTENDED_EVIDENCE_SCHEMA,blocks:[block]});assert.equal((await profileFromSearchDocument(extended)).summary.tensor_count,1);
const broken=structuredClone(extended),value=JSON.parse(broken.properties[0].value);value.blocks[0].sha256=other;broken.properties[0].value=JSON.stringify(value);await assert.rejects(()=>profileFromSearchDocument(broken),/hash mismatch/);
const raw=Buffer.from(JSON.stringify(a)),compressed=gzipSync(raw),record={bytes:compressed.length,decoded_bytes:raw.length,sha256:await searchDigest(compressed),decoded_sha256:await searchDigest(raw)};
assert.equal((await decodeSearchAsset(compressed,record)).summary.tensor_count,2);
await assert.rejects(()=>decodeSearchAsset(compressed,{...record,sha256:other}),/SHA-256/);await assert.rejects(()=>decodeSearchAsset(compressed,{...record,decoded_bytes:1}),/expands/);await assert.rejects(()=>fetchSearchAsset('https://example.com/',{file:'../private'}),/path/);
const header=Buffer.from(JSON.stringify({'model.layers.0.self_attn.q_proj.weight':{dtype:'F32',shape:[2,3],data_offsets:[0,24]}}));const prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(header.length));
const file=new File([prefix,header,Buffer.alloc(24)],'private.safetensors');const fromFile=await profileFromSearchFiles([file]);assert.equal(fromFile.summary.tensor_count,1);assert.equal(fromFile.summary.payload_hash_count,0);assert.equal(fromFile.scope.payload_status,'not_scanned');assert.equal(compareSearchProfiles(fromFile,b).structure.similarity,100);
// Package input must validate both directions without reading complete weight files.
function shard(name,tensorName){
 const header=Buffer.from(JSON.stringify({[tensorName]:{dtype:'F32',shape:[2],data_offsets:[0,8]}}));const prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(header.length));
 class HeaderFile extends File {async arrayBuffer(){throw Error('Search attempted a whole-file payload read');}slice(start,end){assert(end<=8+header.length,'Header search crossed into payload');return super.slice(start,end);}}
 return new HeaderFile([prefix,header,Buffer.alloc(8)],name);
}
const shardA=shard('a.safetensors','a.weight'),shardB=shard('b.safetensors','b.weight');
const shardIndex=new File([JSON.stringify({weight_map:{'a.weight':'a.safetensors','b.weight':'b.safetensors'}})],'model.safetensors.index.json');
const packageProfile=await profileFromSearchFiles([shardA,shardB,shardIndex]);assert.equal(packageProfile.summary.tensor_count,2);assert.equal(packageProfile.summary.payload_hash_count,0);
await assert.rejects(()=>profileFromSearchFiles([shardA,shardIndex]),/missing file/);
await assert.rejects(()=>profileFromSearchFiles([shardA,shardB,shardIndex,shard('extra.safetensors','extra')]),/not bound/);
const wrongIndex=new File([JSON.stringify({weight_map:{'a.weight':'b.safetensors','b.weight':'a.safetensors'}})],'model.safetensors.index.json');
await assert.rejects(()=>profileFromSearchFiles([shardA,shardB,wrongIndex]),/actual shard/);
// Incremental receipts must preserve the model revision and all prior verified files.
const {mergeSearchPayloadCatalogs}=await import('./model-search-payload-catalogs.mjs');
const receiptFile={path:'model.safetensors',file:'files/'+h+'.json.gz',sha256:h,decoded_sha256:h,verified_file_sha256:h,verified_bytes:24,status:'complete'};
const payloadModel={repository:'A/model',revision:'a'.repeat(40),planned_files:1,planned_bytes:24,completed_files:0,verified_bytes:0,status:'incomplete',files:[]};
const completePayload={...payloadModel,completed_files:1,verified_bytes:24,status:'complete',files:[receiptFile]};
const payloadCatalog=(name,model)=>({path:`evidence/models/payload-checks/${name}/catalog.json`,catalog:{schema:'deepbom.full_payload_catalog.v1',models:[model]}});
const payloadBase=payloadCatalog('base',payloadModel),payloadUpdate=payloadCatalog('update',completePayload);
const mergedPayloads=mergeSearchPayloadCatalogs([payloadBase,payloadUpdate]);
assert.equal(mergedPayloads.get('A/model').catalogPath,payloadUpdate.path);
assert.equal(mergeSearchPayloadCatalogs([payloadBase]).get('A/model').catalogPath,payloadBase.path);
for(const patch of [{revision:'b'.repeat(40)},{planned_files:2},{status:'incomplete'},{files:[]},{verified_bytes:0}]){
 assert.throws(()=>mergeSearchPayloadCatalogs([payloadBase,payloadCatalog('update',{...completePayload,...patch})]));
}
assert.throws(()=>mergeSearchPayloadCatalogs([payloadBase,payloadBase]),/Duplicate payload catalog/);
assert.throws(()=>mergeSearchPayloadCatalogs([payloadBase,payloadCatalog('update',{...completePayload,repository:'B/unbound'})]),/no base model/);
assert.throws(()=>mergeSearchPayloadCatalogs([payloadCatalog('base',completePayload),payloadCatalog('update',{...completePayload,files:[{...receiptFile,sha256:other}]})]),/changed a verified receipt/);
assert.throws(()=>mergeSearchPayloadCatalogs([payloadBase,payloadCatalog('update',{...completePayload,files:[{...receiptFile,file:'../outside.json.gz'}]})]));
const catalog=JSON.parse(await readFile('web/search/data/catalog.json'));const index=await decodeSearchAsset(new Uint8Array(await readFile('web/search/data/'+catalog.index.file)),catalog.index);
assert.equal(index.models.length,catalog.scope.indexed_models);assert(index.models.length>=40);
// The initial corpus is filtered by publisher/license. Explicit additions are
// instead bound to reviewed, immutable graph/header record manifests.
const selectedRecords=new Map();
for(const path of [index.policy.graph_records,index.policy.header_records].filter(Boolean)){
 const bytes=await readFile(path),source=index.sources.find(s=>s.path===path);assert(source,'Selected manifest must be bound by the index');assert.equal(await searchDigest(bytes),source.sha256);
 const manifest=JSON.parse(path.endsWith('.gz')?gunzipSync(bytes):bytes);
 for(const row of manifest.models){assert(!selectedRecords.has(row.id),'Duplicate selected record');selectedRecords.set(row.id,row);}
}
for(const m of index.models){
 if(index.policy.publishers.includes(m.repository.split('/')[0])&&index.policy.declared_licenses.includes(m.license))continue;
 const selected=selectedRecords.get(m.id);assert(selected,'Outside the initial selection without an explicit recorded admission: '+m.id);
 for(const key of ['repository','revision','license','artifact_sha256'])assert.equal(m[key],selected[key],m.id+' '+key);
 assert.equal(m.profile.decoded_sha256,selected.profile.decoded_sha256,'Admission binds the actual derived profile');
 assert.equal(m.evidence.source_descriptor.path,selected.evidence.source_descriptor.path);
}
assert.equal(new Set(index.models.map(m=>m.id)).size,index.models.length);
const measured=scoreImpact(index.models);assert.deepEqual(measured,index.impact);
let total=0,hashes=0;
for(const m of index.models){
 const doc=await decodeSearchAsset(new Uint8Array(await readFile('web/search/data/'+m.profile.file)),m.profile),verified=validateSearchProfile(doc);
 if(verified.graph){assert.deepEqual(m.summary.graph,verified.summary.graph);}
 if(m.evidence.public_bom){const bom=JSON.parse(await readFile('web'+m.evidence.public_bom));assert.equal(bom.metadata.component.version,m.revision);assert.equal(bom.metadata.component.name,m.repository);assert.deepEqual(bom.components.map(c=>c.name),doc.scope.selected_files);for(const file of bom.components)assert.equal(file.hashes?.[0]?.content,m.artifact_sha256&&doc.scope.selected_files.length===1?m.artifact_sha256:undefined);assert.equal(bom.metadata.component.externalReferences.find(r=>r.type==='evidence').hashes[0].content,m.profile.sha256);}

 assert.equal(verified.identity.revision,m.revision);assert.equal(verified.summary.tensor_count,m.summary.tensor_count);assert.equal(compareSearchSummaries(verified.summary,m.summary).structure.similarity,100);assert.equal(verified.summary.excluded_tensor_count,m.summary.excluded_tensor_count);if(!verified.graph)assert.equal(verified.summary.excluded_tensor_count,0);total+=verified.summary.tensor_count;hashes+=verified.summary.payload_hash_count;
}
console.log(JSON.stringify({status:'passed',models:index.models.length,tensors:total,payload_hashes:hashes,checks:['exact multiset arithmetic','directional coverage','layer positions','name aliases','dtype and unknowns','one-to-one duplicate handling','hash equality boundaries','constant exclusion','BigInt cardinality','missing and dynamic tensors','publisher-balanced spread','no popularity influence','unranked single-publisher catalog','imported scores recomputed','Extended BOM hash rejection','bounded decompression','path confinement','local SafeTensors headers','shard closure without payload reads','every public profile integrity and self-match']}));
