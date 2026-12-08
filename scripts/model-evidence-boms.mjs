import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir,readdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {spawnSync} from 'node:child_process';
import {assertCycloneDx17} from './cyclonedx-17-schema.mjs';
import {assertSpdx23} from './spdx-23-schema.mjs';
import {assertSpdx30} from './spdx-30-schema.mjs';
const root='evidence/models',args=process.argv.slice(2),mode=args.shift();
assert(['build','check'].includes(mode),'Use build or check');
assert(args.length===0||(args.length===2&&args[0]==='--snapshot'),'Expected --snapshot ID');
const history=JSON.parse(await readFile(`${root}/index.json`,'utf8'));
const ids=args.length?[args[1]]:mode==='build'?[history.latest]:(await readdir(`${root}/boms`));
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const encode=value=>JSON.stringify(value)+'\n';
const pretty=value=>JSON.stringify(value,null,2)+'\n';
const standards=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'];
const boundary='Inventory from pinned repository declarations and recorded static checks. Inspection status is explicit. Native checksums contain only locally verified complete-file hashes; upstream digests of unscanned files remain declarations. No inferred runtime dependencies, training provenance, accuracy, performance, license conclusions or publisher authentication.';
const generator={schema:'deepbom.receipt_model_inventory.v1',source:'scripts/model-evidence-boms.mjs',sha256:hash(await readFile(new URL(import.meta.url)))};
const noLicense='https://spdx.org/rdf/3.0.1/terms/ExpandedLicensing/NoAssertionLicense';
const modelPath=repo=>repo.replace('/','--')+'-'+hash(repo).slice(0,8);
const raw=file=>'https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/'+file;
const resolve=(repo,revision,file)=>`https://huggingface.co/${repo}/resolve/${revision}/${file.split('/').map(encodeURIComponent).join('/')}`;
const date=value=>new Date(value).toISOString().replace(/\.\d{3}Z$/,'Z');
const uuid=value=>{const chars=hash(value).slice(0,32).split('');chars[12]='5';chars[16]='8';const s=chars.join('');return `urn:uuid:${s.slice(0,8)}-${s.slice(8,12)}-${s.slice(12,16)}-${s.slice(16,20)}-${s.slice(20)}`;};
async function save(file,value){
 const bytes=Buffer.isBuffer(value)?value:Buffer.from(value);
 assert(bytes.length<=16*1024**2,`Generated file exceeds 16 MiB: ${file}`);
 try{assert.deepEqual(await readFile(file),bytes,`Archived BOM differs: ${file}`);}catch(error){if(error.code!=='ENOENT')throw error;assert.equal(mode,'build',`Missing ${file}`);await writeFile(file,bytes);}
 return {path:file,sha256:hash(bytes),bytes:bytes.length,url:raw(file)};
}
function inventory(model,row,graphs){
 const files=new Map(model.files.map(f=>[f.path,{...f,revision:model.revision,inspection:'not_inspected',verified_sha256:null}]));
 for(const f of row.files){assert(files.has(f.path),'Inspected file absent from manifest');Object.assign(files.get(f.path),{inspection:f.verification,verified_sha256:f.verified_file_sha256??null,tensor_count:f.tensor_count,dtypes:f.dtypes,header_sha256:f.header_sha256,header_bytes:f.header_bytes,numerical_integrity:f.numerical_integrity});}
 for(const f of row.metadata){assert(files.has(f.path));Object.assign(files.get(f.path),{inspection:'verified_metadata',verified_sha256:f.verified_sha256});}
 for(const g of graphs){
  const prior=files.get(g.file.path);if(prior)assert.equal(prior.revision,g.revision,'Ambiguous artifact revision');
  const record={...g.file,revision:g.revision,inspection:g.status==='artifact_analyzed'?'artifact_analyzed':g.assessment_status,verified_sha256:g.status==='artifact_analyzed'?g.verified_file_sha256:null};
  files.set(g.file.path,record);
  for(const f of g.verified_companions||[])files.set(f.path,{path:f.path,size_bytes:f.size_bytes,revision:g.revision,upstream_sha256:f.sha256,inspection:'verified_external_file',verified_sha256:f.sha256});
 }
 return [...files.values()].sort((a,b)=>a.path.localeCompare(b.path));
}
function documents(context,evidenceUrl,evidenceHash){
 const {model,files,scope,snapshot_id}=context,created=date(context.recorded_through),key=hash(encode(context));
 const source=`https://huggingface.co/${model.repository}/tree/${model.revision}`;
 const identity=`https://deepbom.org/model-inventory/${key}`,fileId=f=>hash(`${f.revision}/${f.path}`);
 const facts={schema:generator.schema,snapshot_id,repository:model.repository,revision:model.revision,inspection_status:scope.status,inventory_scope:scope.inventory_scope,license_declaration:model.license_declaration,evidence_url:evidenceUrl,evidence_sha256:evidenceHash,interpretation:boundary};
 const cdxFile=f=>({type:'file','bom-ref':`file:${fileId(f)}`,name:f.path,version:f.revision,...(f.verified_sha256?{hashes:[{alg:'SHA-256',content:f.verified_sha256}]}:{}),externalReferences:[{type:'distribution',url:resolve(model.repository,f.revision,f.path)}],properties:[{name:'deepbom:inspection',value:f.inspection},{name:'deepbom:observed_file_record',value:encode(f).trim()}]});
 const modelRef=`model:${key}`;
 const cdx={$schema:'http://cyclonedx.org/schema/bom-1.7.schema.json',bomFormat:'CycloneDX',specVersion:'1.7',serialNumber:uuid(encode(context)),version:1,metadata:{timestamp:created,tools:{components:[{type:'application',name:'DEEPBOM receipt inventory exporter',version:'1'}]},component:{type:'machine-learning-model','bom-ref':modelRef,name:model.repository,version:model.revision,description:boundary,externalReferences:[{type:'vcs',url:source},{type:'evidence',url:evidenceUrl,hashes:[{alg:'SHA-256',content:evidenceHash}]}],properties:[{name:'deepbom:inspection_status',value:scope.status},{name:'deepbom:inventory_scope',value:scope.inventory_scope},{name:'deepbom:receipt_inventory',value:encode(facts).trim()}]}},components:files.map(cdxFile),dependencies:[{ref:modelRef,dependsOn:files.map(f=>`file:${fileId(f)}`)}],compositions:[{aggregate:'incomplete',assemblies:[modelRef]}]};
 const spdxPackage=(id,name,location,purpose,version,verified)=>({SPDXID:id,name,downloadLocation:location,primaryPackagePurpose:purpose,versionInfo:version,filesAnalyzed:false,licenseConcluded:'NOASSERTION',licenseDeclared:'NOASSERTION',copyrightText:'NOASSERTION',...(verified?{checksums:[{algorithm:'SHA256',checksumValue:verified}]}:{})});
 const spdx={spdxVersion:'SPDX-2.3',dataLicense:'CC0-1.0',SPDXID:'SPDXRef-DOCUMENT',name:`Model inventory: ${model.repository}`,documentNamespace:identity+'/spdx-2.3',creationInfo:{created,creators:['Tool: DEEPBOM-receipt-inventory-1']},documentDescribes:['SPDXRef-Model'],packages:[{...spdxPackage('SPDXRef-Model',model.repository,source,'OTHER',model.revision),sourceInfo:encode(facts).trim()},...files.map(f=>({...spdxPackage(`SPDXRef-File-${fileId(f)}`,f.path,resolve(model.repository,f.revision,f.path),'FILE',f.revision,f.verified_sha256),sourceInfo:encode(f).trim()}))],relationships:[...files.map(f=>({spdxElementId:'SPDXRef-Model',relationshipType:'CONTAINS',relatedSpdxElement:`SPDXRef-File-${fileId(f)}`,comment:'Published file inventory; inspect sourceInfo for verification scope. No runtime dependency assertion.'}))],annotations:[{annotationDate:created,annotationType:'OTHER',annotator:'Tool: DEEPBOM-receipt-inventory-1',comment:encode(facts).trim()}],comment:boundary};
 const base=identity+'/spdx-3.0.1',id=name=>base+'/'+name,creationInfo='_:creation';
 const graph=[{type:'CreationInfo','@id':creationInfo,specVersion:'3.0.1',created,createdBy:[id('tool')]},{type:'SoftwareAgent',spdxId:id('tool'),name:'DEEPBOM receipt inventory exporter 1',creationInfo}];
 const add=(key,type,fields)=>{const spdxId=id(key);graph.push({type,spdxId,creationInfo,...fields});return spdxId;};
 const license=add('data-license','simplelicensing_LicenseExpression',{simplelicensing_licenseExpression:'CC0-1.0'});
 const rootId=add('model','software_Package',{name:model.repository,software_primaryPurpose:'model',software_packageVersion:model.revision,software_downloadLocation:source,software_sourceInfo:encode(facts).trim(),comment:boundary});
 const rel=(key,from,type,to)=>add(key,'Relationship',{from,relationshipType:type,to:[to],completeness:'noAssertion'});
 rel('model-declared',rootId,'hasDeclaredLicense',noLicense);rel('model-concluded',rootId,'hasConcludedLicense',noLicense);
 for(const f of files){const k=fileId(f),file=add('file-'+k,'software_File',{name:f.path,software_primaryPurpose:'file',comment:encode({...f,download_location:resolve(model.repository,f.revision,f.path)}).trim(),...(f.verified_sha256?{verifiedUsing:[{type:'Hash',algorithm:'sha256',hashValue:f.verified_sha256}]}:{})});rel('contains-'+k,rootId,'contains',file);rel('declared-'+k,file,'hasDeclaredLicense',noLicense);rel('concluded-'+k,file,'hasConcludedLicense',noLicense);}
 add('evidence','Annotation',{subject:rootId,annotationType:'other',contentType:'application/json',statement:encode(facts).trim()});
 add('document','SpdxDocument',{name:`Model inventory: ${model.repository}`,dataLicense:license,profileConformance:['core','software','simpleLicensing'],rootElement:[rootId],element:graph.filter(r=>r.spdxId).map(r=>r.spdxId),comment:boundary});
 return {'cyclonedx-1.7':cdx,'spdx-2.3':spdx,'spdx-3.0.1':{'@context':'https://spdx.org/rdf/3.0.1/spdx-context.jsonld','@graph':graph}};
}
function validateDocuments(docs,files){
 assertCycloneDx17(docs['cyclonedx-1.7']);assertSpdx23(docs['spdx-2.3']);assertSpdx30(docs['spdx-3.0.1']);
 const cdx=docs['cyclonedx-1.7'],spdx=docs['spdx-2.3'],graph=docs['spdx-3.0.1']['@graph'];
 const cdxRefs=new Set([cdx.metadata.component['bom-ref'],...cdx.components.map(c=>c['bom-ref'])]);assert.equal(cdxRefs.size,files.length+1);
 for(const r of cdx.dependencies){assert(cdxRefs.has(r.ref));for(const id of r.dependsOn)assert(cdxRefs.has(id));}
 const packages=spdx.packages.slice(1),nodes=graph.filter(n=>n.type==='software_File');assert.equal(packages.length,files.length);assert.equal(nodes.length,files.length);
 for(const [i,f]of files.entries()){
  assert.equal(cdx.components[i].hashes?.[0]?.content??null,f.verified_sha256);assert.equal(packages[i].checksums?.[0]?.checksumValue??null,f.verified_sha256);assert.equal(nodes[i].verifiedUsing?.[0]?.hashValue??null,f.verified_sha256);
  if(f.verified_sha256)assert(/^[a-f0-9]{64}$/.test(f.verified_sha256));
  assert.equal(JSON.parse(cdx.components[i].properties.find(p=>p.name==='deepbom:observed_file_record').value).upstream_sha256,f.upstream_sha256);
 }
 assert(!cdx.metadata.component.hashes);assert(!spdx.packages[0].checksums);assert(!graph.find(n=>n.type==='software_Package').verifiedUsing);
 assert(!graph.some(n=>n.type==='ai_AIPackage'),'AI profile mandatory declarations must not be invented');
}
let checked=0;
for(const snapshotId of ids){
 assert(history.runs.some(r=>r.id===snapshotId),'Unknown snapshot');
 const snapshot=`${root}/runs/${snapshotId}`,meta=JSON.parse(await readFile(`${snapshot}/run.json`,'utf8'));
 const evidenceBytes=await readFile(`${snapshot}/evidence.json.gz`),summary=JSON.parse(await readFile(`${snapshot}/summary.json`,'utf8'));
 const evidence=JSON.parse(gunzipSync(evidenceBytes)),inputs=JSON.parse(gunzipSync(await readFile(`${snapshot}/manifest.json.gz`))).models;
 const out=`${root}/boms/${snapshotId}`;if(mode==='build')await mkdir(out,{recursive:true});
 const catalog={schema:'deepbom.model_bom_catalog.v1',snapshot_id:snapshotId,source_commit:meta.source_commit,generator,source_evidence_sha256:hash(evidenceBytes),interpretation:boundary,models:[]};
 const zipFiles=[];
 for(const model of inputs.models){
  const row=evidence.rows.find(r=>r.repository===model.repository),result=summary.models.find(r=>r.repository===model.repository),graphs=evidence.supplemental_graph_evidence.rows.filter(r=>r.repository===model.repository);
  assert(row&&result);const files=inventory(model,row,graphs),inspected=files.filter(f=>['bounded_header_ranges','entire_file_sha256_and_payload_scan','verified_metadata','artifact_analyzed','verified_external_file'].includes(f.inspection));
  const declarationOnly=!['full_file_verified','structure_verified','selected_artifacts_verified'].includes(result.status);
  const scope={status:result.status,inventory_scope:declarationOnly?'declaration_only_uninspected_model':'declared_file_inventory_with_recorded_static_checks',known_files:files.length,files_with_recorded_checks:inspected.length,verified_file_hashes:files.filter(f=>f.verified_sha256).length,model_execution:false,performance_or_accuracy_measured:false};
  const context={schema:generator.schema,snapshot_id:snapshotId,recorded_through:meta.recorded_through,generator,model:{repository:model.repository,revision:model.revision,license_declaration:model.license_declaration},scope,files,inspection_receipt:row,supplemental_artifacts:graphs,producers:[evidence,...(evidence.additional_inspection_runs||[])].filter(r=>r.producer_sha256===row.producer_sha256).map(r=>({producer:r.producer,producer_sha256:r.producer_sha256})),source_evidence_sha256:hash(evidenceBytes)};
  const directory=`${out}/${modelPath(model.repository)}`;if(mode==='build')await mkdir(directory,{recursive:true});
  const ev=await save(`${directory}/evidence.json`,encode(context));const docs=documents(context,ev.url,ev.sha256);validateDocuments(docs,files);
  const downloads={};for(const standard of standards){downloads[standard]=await save(`${directory}/${standard}.json`,encode(docs[standard]));zipFiles.push(downloads[standard].path);checked++;}
  zipFiles.push(ev.path);
  const readme=[`# ${model.repository}`,'',`Pinned repository revision: [${model.revision}](https://huggingface.co/${model.repository}/tree/${model.revision}).`,'',`**Inspection status: ${scope.status}.** ${declarationOnly?'This is a declaration-only inventory. Model artifact inspection was not completed; do not treat this BOM as verification of the model.':'This BOM combines published file declarations with the explicitly recorded artifact checks. See evidence.json for per-file verification scope.'}`,'',`${scope.known_files} known files; ${scope.files_with_recorded_checks} files with recorded checks; ${scope.verified_file_hashes} locally verified complete-file hashes. These numbers include configuration files and selected supplemental artifacts.`, '',...standards.map(s=>`- [Download ${s} JSON](${downloads[s].url}) · [View on GitHub](${s}.json) · SHA-256: \`${downloads[s].sha256}\``),`- [Download evidence JSON](${ev.url}) · [View evidence](evidence.json)`,'',boundary,'','Import the JSON version supported by your consumer. This is an artifact file inventory, not a complete product or environment dependency BOM. SPDX 3.0.1 uses Core, Software and SimpleLicensing; the AI profile is not claimed because mandatory publisher declarations are unavailable. For a product BOM, retain these model/file identities and the evidence boundary when merging.','',`[All model BOMs](../README.md) · [Inspection history](../../../README.md)`,''].join('\n');
  const report=await save(`${directory}/README.md`,readme);zipFiles.push(report.path);
  catalog.models.push({repository:model.repository,revision:model.revision,directory:directory.slice(out.length+1),...scope,evidence:ev,downloads,report});
 }
 const archive=`${out}/all-model-boms.zip`;
 if(mode==='build'){
  const result=spawnSync('python3',['-c',`import json,sys,zipfile,pathlib,io\nroot=pathlib.Path(sys.argv[1]);out=root/'all-model-boms.zip';buf=io.BytesIO()\nwith zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:\n for name in sorted(json.load(sys.stdin)):\n  p=pathlib.Path(name);i=zipfile.ZipInfo(str(p.relative_to(root)),(2026,1,1,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED;i.external_attr=0o644<<16;z.writestr(i,p.read_bytes())\ndata=buf.getvalue()\nif out.exists():\n assert out.read_bytes()==data,'Existing BOM archive differs'\nelse: out.write_bytes(data)`,out],{input:JSON.stringify(zipFiles),encoding:'utf8',maxBuffer:1024**2});assert.equal(result.status,0,result.stderr);
 }
 const zip=await readFile(archive);assert(zip.length<64*1024**2,'BOM archive exceeds 64 MiB');catalog.archive={path:archive,url:raw(archive),sha256:hash(zip),bytes:zip.length};
 const tested=spawnSync('python3',['-c',`import json,sys,zipfile,pathlib\nroot=pathlib.Path(sys.argv[1]);expected=json.load(sys.stdin)\nwith zipfile.ZipFile(root/'all-model-boms.zip') as z:\n assert z.testzip() is None\n assert sorted(z.namelist())==sorted(str(pathlib.Path(p).relative_to(root)) for p in expected)\n assert sum(i.file_size for i in z.infolist())<128*1024**2\n for p in expected: assert z.read(str(pathlib.Path(p).relative_to(root)))==pathlib.Path(p).read_bytes()`,out],{input:JSON.stringify(zipFiles),encoding:'utf8'});assert.equal(tested.status,0,tested.stderr);
 await save(`${out}/catalog.json`,pretty(catalog));
 const only=catalog.models.filter(m=>m.inventory_scope==='declaration_only_uninspected_model').length;
 const readme=['# Download a BOM for each model','',`**${catalog.models.length} models · ${catalog.models.length*3} standard BOM JSON files.** ${catalog.models.length-only} models include completed static checks; ${only} have declaration-only inventories because inspection was blocked or exceeded input limits.`,'',`[Download all model BOMs and evidence](${catalog.archive.url}) · [Machine-readable download catalog](catalog.json) · [Recorded inspection report](../../runs/${snapshotId}/README.md)`,'',`Archive SHA-256: \`${catalog.archive.sha256}\``,'',boundary,'','## Use a BOM','', 'Choose a model and download the standard version your tool accepts. Each model page includes raw JSON links and SHA-256 checksums. The catalog provides URLs and digests for automation. The snapshot paths are retained; for a Git commit permalink, use GitHub’s **Copy permalink** on a file or replace `main` in a raw URL with the commit that contains this catalog.','', 'Whole-file hashes are omitted for unscanned files. Upstream digests, header hashes and license declarations remain explicitly labeled source evidence. No single verified model hash is invented for a multi-file repository. A declaration-only BOM can identify published inputs but cannot prove that those inputs were inspected.','','| Model | Inspection status | Known files | Files with checks | BOM formats |','| --- | --- | ---: | ---: | --- |',...catalog.models.map(m=>`| [${m.repository}](${m.directory}/README.md) | ${m.status} | ${m.known_files} | ${m.files_with_recorded_checks} | [CycloneDX 1.7](${m.downloads['cyclonedx-1.7'].url}) · [SPDX 2.3](${m.downloads['spdx-2.3'].url}) · [SPDX 3.0.1](${m.downloads['spdx-3.0.1'].url}) |`),''].join('\n');
 await save(`${out}/README.md`,readme);
 const expected=[...catalog.models.map(m=>m.directory),'README.md','catalog.json','all-model-boms.zip'].sort();assert.deepEqual((await readdir(out)).sort(),expected);
 console.log(`Model BOMs ${snapshotId}: ${catalog.models.length} models, ${catalog.models.length*3} schema-valid BOMs; ${only} declaration-only; native hashes restricted to verified files.`);
}
console.log(`Validated ${checked} standard documents and deterministic downloadable archives.`);
