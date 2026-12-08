import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {copyFile,mkdir,mkdtemp,readFile,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {validateStandardBom} from '../web/lib/bom-input.js';
import {createManifest,verifyManifest} from '../skills/deepbom-aibom/scripts/manifest.mjs';
const out=path.resolve('web/guides/reference/aibom-authoring/example');
const temp=await mkdtemp(path.join(tmpdir(),'deepbom-authoring-'));
const sha=b=>createHash('sha256').update(b).digest('hex');
const json=async(file,obj)=>writeFile(file,JSON.stringify(obj,null,file.endsWith('reconciliation.json')?0:2)+'\n');
const run=(args,ok=true)=>{const r=spawnSync(process.execPath,[path.resolve('bin/deepbom.mjs'),...args],{cwd:out,encoding:'utf8',maxBuffer:32*1024*1024});if(ok)assert.equal(r.status,0,r.stderr);else assert.notEqual(r.status,0);return r;};
try{
 await mkdir(out,{recursive:true});
 await copyFile('channels/LICENSE',out+'/LICENSE');
 assert((await readFile(out+'/NOTICE','utf8')).includes('Apache-2.0'));
 await copyFile('web/guides/evidence-ir/standards/examples/observable.onnx',out+'/observable.onnx');
 await copyFile('web/guides/reference/bom-integration/software-example.cdx.json',out+'/software.cdx.json');
 const declaration=JSON.parse(await readFile('web/guides/evidence-ir/standards/examples/cyclonedx-1.7.input.json','utf8'));
 declaration.source={name:'Synthetic fixture publisher declaration',uri:'urn:deepbom:example:aibom-authoring:sources'};
 await json(out+'/declaration.json',declaration);
 const profile='# Synthetic AI BOM source profile\n\nThis is a test fixture, not an IBM, NVIDIA, Hugging Face or clinical model release.\n\n- Organization: Fixture supplier\n- Artifact: observable.onnx\n- Artifact SHA-256: '+declaration.artifact_sha256+'\n- Standard: CycloneDX 1.7\n- Declaration source: urn:deepbom:example:aibom-authoring:sources\n- Publisher declaration: declaration.json\n- Product inventory: software.cdx.json\n- Relationship: inventory; no product-to-model runtime dependency asserted\n\nThe synthetic publisher declares the model task as classification and references\na fixture dataset. These claims only exercise native field input and preservation.\nTraining provenance, measured quality, safety and license conclusions are not\nestablished by this demonstration. No signature is produced.\n\n## Fixture supplier\n\nName: Fixture supplier. URL: https://example.invalid.\n\n## Fixture dataset\n\nThe declared data component has bom-ref fixture-data, name Declared dataset,\nand dataset entry named Fixture data at https://example.invalid/data.\n\n## Fixture limitation\n\nTechnical limitation: Fixture declaration only.\n\n## Fixture dependency declaration\n\nThis synthetic publisher explicitly declares a model-to-fixture-data dependency.\nIt is a test relationship, not a dependency inferred from training provenance.\nThe separate software product includes the model as inventory only.\n';
 await writeFile(out+'/SOURCES.md',profile);
 const claims={schema:'deepbom.aibom_claim_sources.example.v1',claims:[
  {input_pointer:'/subject/supplier',source:'SOURCES.md#source-profile',revision_or_sha256:sha(Buffer.from(profile.trim())),locator:'Fixture supplier',claim:'Fixture supplier is the synthetic publisher; its declared URL is https://example.invalid',status:'DECLARED_UNVERIFIED'},
  {input_pointer:'/subject/modelCard/modelParameters/task',source:'SOURCES.md#source-profile',revision_or_sha256:sha(Buffer.from(profile.trim())),locator:'Synthetic publisher declaration',claim:'classification',status:'DECLARED_UNVERIFIED'},
  {input_pointer:'/subject/modelCard/modelParameters/datasets',source:'SOURCES.md#source-profile',revision_or_sha256:sha(Buffer.from(profile.trim())),locator:'Synthetic publisher declaration',claim:'Fixture dataset reference; not independently established training provenance',status:'DECLARED_UNVERIFIED'},
  {input_pointer:'/subject/modelCard/considerations/technicalLimitations',source:'SOURCES.md#source-profile',revision_or_sha256:sha(Buffer.from(profile.trim())),locator:'Fixture limitation',claim:'Fixture declaration only',status:'DECLARED_UNVERIFIED'},
  {input_pointer:'/document/components',source:'SOURCES.md#source-profile',revision_or_sha256:sha(Buffer.from(profile.trim())),locator:'Fixture dataset',claim:'Declared dataset, bom-ref fixture-data, with Fixture data at https://example.invalid/data',status:'DECLARED_UNVERIFIED'},
  {input_pointer:'/document/dependencies',source:'SOURCES.md#source-profile',revision_or_sha256:sha(Buffer.from(profile.trim())),locator:'Fixture dependency declaration',claim:'Explicit synthetic model-to-fixture-data dependency; not inferred from a training dataset reference',status:'DECLARED_UNVERIFIED'}
 ],unresolved:[{claim:'training provenance',reason:'No real training records supplied'},{claim:'measured model quality or safety',reason:'The model is not executed'}]};
 // Every authored native value must be covered by a resolvable source row.
 const claimPointers=claims.claims.map(row=>row.input_pointer);
 for(const row of claims.claims){
  let value=declaration;
  for(const key of row.input_pointer.slice(1).split('/').map(k=>k.replaceAll('~1','/').replaceAll('~0','~')))value=value?.[key];
  assert.notEqual(value,undefined,`unresolved claim pointer ${row.input_pointer}`);
  assert.equal(row.revision_or_sha256,sha(Buffer.from(profile.trim())));
 }
 let coveredDeclarationLeaves=0;
 function checkClaimCoverage(value,pointer){
  if(value&&typeof value==='object'){for(const [key,child]of Object.entries(value))checkClaimCoverage(child,pointer+'/'+key.replaceAll('~','~0').replaceAll('/','~1'));return;}
  assert(claimPointers.some(p=>pointer===p||pointer.startsWith(p+'/')),`missing source record for ${pointer}`);
  coveredDeclarationLeaves++;
 }
 checkClaimCoverage(declaration.subject,'/subject');checkClaimCoverage(declaration.document,'/document');
 await json(out+'/claims.json',claims);
 declaration.authoring={claim_sources:claims.claims,unresolved:claims.unresolved};
 await json(out+'/declaration.json',declaration);
 await writeFile(out+'/SOURCES.md',profile+'\n```deepbom-bom-input\n'+JSON.stringify(declaration,null,2)+'\n```\n');
 const artifact='observable.onnx',base=['audit',artifact,'--output-format','cyclonedx'];
 const template=JSON.parse(run([...base,'--bom-input-template']).stdout);assert.equal(template.artifact_sha256,declaration.artifact_sha256);assert.equal(template.artifact_set_sha256,declaration.artifact_set_sha256);
 run([...base,'--bom-input',out+'/SOURCES.md','-o',out+'/model.cdx.json']);
 run([...base,'--bom-input',out+'/SOURCES.md','--merge-bom',out+'/software.cdx.json','-o',out+'/product.cdx.json']);
 const model=JSON.parse(await readFile(out+'/model.cdx.json','utf8')),product=JSON.parse(await readFile(out+'/product.cdx.json','utf8'));
 for(const [name,bom]of [['model.cdx.json',model],['product.cdx.json',product]])await writeFile(out+'/'+name,JSON.stringify(bom)+'\n');
 for(const bom of [model,product])validateStandardBom(bom,'cyclonedx-1.7');
 assert.equal(model.metadata.component.supplier.name,'Fixture supplier');assert.equal(model.metadata.component.modelCard.modelParameters.task,'classification');
 const receipt=JSON.parse(model.properties.find(p=>p.name==='deepbom:bomInput').value);assert(JSON.stringify(receipt).includes('DECLARED_UNVERIFIED'));
 const subject=product.components.find(c=>c.type==='machine-learning-model');assert(subject);
 const preserved=JSON.parse(subject.properties.find(p=>p.name==='deepbom:integration:sourceBom').value);
 assert.deepEqual(preserved.metadata.component.modelCard,model.metadata.component.modelCard);
 assert.deepEqual(preserved.properties.find(p=>p.name==='deepbom:bomInput'),model.properties.find(p=>p.name==='deepbom:bomInput'));
 assert(!product.dependencies?.find(d=>d.ref===product.metadata.component['bom-ref'])?.dependsOn.includes(subject['bom-ref']));
 const rec=JSON.parse(run(['verify',artifact,'--bom',out+'/model.cdx.json','--json']).stdout);
 assert.equal(rec.status,'reconciled_no_contradiction');assert.equal(rec.counts.mismatch,0);assert(rec.counts.not_assessable_from_artifact>0);assert.equal(rec.coverage_complete,false);
 // Local paths are not useful in a public receipt. The reconciliation uses file basenames.
 await json(out+'/reconciliation.json',rec);
 const bad=structuredClone(declaration);bad.artifact_sha256='0'.repeat(64);await json(temp+'/wrong-input.json',bad);
 const rejected=run([...base,'--bom-input',temp+'/wrong-input.json'],false);assert.match(rejected.stderr,/SHA-256|sha256|artifact/i);
 const changed=structuredClone(model);changed.metadata.component.hashes.find(h=>h.alg==='SHA-256').content='0'.repeat(64);await json(temp+'/wrong-bom.json',changed);
 const mismatch=run(['verify',artifact,'--bom',temp+'/wrong-bom.json','--json'],false);assert(!mismatch.stdout.includes('"status": "reconciled_no_contradiction"'));
 const external=process.env.CYCLONEDX_CLI;let independent={status:'not_run'};
 if(external){
  const records=[];
  for(const name of ['model.cdx.json','product.cdx.json']){const r=spawnSync(external,['validate','--input-file',out+'/'+name,'--input-version','v1_7','--fail-on-errors'],{encoding:'utf8'});assert.equal(r.status,0,r.stdout+r.stderr);records.push({file:name,status:'pass'});}
  independent={status:'pass',tool:'CycloneDX CLI',binary_sha256:sha(await readFile(external)),version:spawnSync(external,['--version'],{encoding:'utf8'}).stdout.trim(),records};
 }
 const validation={schema:'deepbom.aibom_authoring_example_validation.v1',generated_at:new Date().toISOString(),fixture_only:true,standard:'CycloneDX 1.7',analyzer_version:JSON.parse(await readFile('package.json','utf8')).version,cli_source_sha256:sha(await readFile('bin/deepbom.mjs')),wasm_sha256:sha(await readFile('pkg/tflite_wasm_audit_bg.wasm')),checks:{template_identity:'pass',native_schema_and_references:'pass',source_declaration_preserved:'pass',all_native_declarations_have_source_records:'pass',covered_declaration_leaves:coveredDeclarationLeaves,model_card_preserved_in_product:'pass',inventory_does_not_infer_dependency:'pass',wrong_declaration_hash_rejected:'pass',wrong_bom_hash_rejected:'pass'},reconciliation:{status:rec.status,counts:rec.counts,coverage_complete:rec.coverage_complete},independent_validation:independent,signature_created:false};
 await json(out+'/validation.json',validation);
 const names=['observable.onnx','software.cdx.json','SOURCES.md','claims.json','declaration.json','model.cdx.json','product.cdx.json','reconciliation.json','validation.json','LICENSE','NOTICE'];
 const manifest=await createManifest(out,names);await json(out+'/release.manifest.json',manifest);assert.equal((await verifyManifest(out,manifest)).status,'pass');
 const pack=spawnSync('python',['-c','import sys,zipfile,pathlib; root=pathlib.Path(sys.argv[1]); z=zipfile.ZipFile(sys.argv[2],"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9); [z.write(p,p.name) for p in sorted(root.iterdir()) if p.is_file()]; z.close()',out,path.resolve(out,'../example.zip')],{encoding:'utf8'});assert.equal(pack.status,0,pack.stderr);
 await json('.local-validation/cyclonedx-contribution-20261207/demo-validation.json',validation);
 console.log(JSON.stringify({status:'pass',files:names.length+1,counts:rec.counts,independent:independent.status}));
}finally{await rm(temp,{recursive:true,force:true});}
