import {canonicalJson,truncateText} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
import {validateArtifactEvidenceEnvelope} from './artifact-evidence-envelope.js';
import {validateArtifactEvidenceIr} from './artifact-ir.js';
import {validateWeightLineage} from './weight-lineage.js';
import {validateChangePolicyResult} from './change-policy.js';
import {validateReceiptChain,linkReceipts} from './receipt-chain.js';
import {validateSemanticArtifactDiff} from './semantic-artifact-diff.js';
import {ANALYZER_SEMANTIC_VERSION} from './app-config.js';
import {reviewerBom} from './reviewer-bom.js';
import {CONTEXT_SCHEMA,validateArtifactContexts} from './reviewer-context.js';
import {createDisclosureReview} from './release-disclosure.js';
import {REVIEW_CROSSWALK,REVIEW_BOUNDARY} from './reviewer-crosswalk.js';
import {REVIEW_RECORD_SCHEMA,copyCheckedReviewerRecord,sealReviewerRecord} from './reviewer-record.js';
export {REVIEW_RECORD_SCHEMA} from './reviewer-record.js';
const hash=/^[a-f0-9]{64}$/;
const digest=d=>sha256TextHex(canonicalJson(d));
// Own the projection graph: editing a review must never mutate supplied IR,
// another record, or the shared standards crosswalk. Canonicalize only once.
const clone=d=>JSON.parse(canonicalJson(d));
const text=(v,max=4096)=>typeof v==='string'?truncateText(v,max):v;
export function reviewDeclarationsTemplate(){return {schema:CONTEXT_SCHEMA,artifact_contexts:[],trace_ids:{change_request:'',problem_report:'',hazard:'',risk_control:'',verification:''},product:'',module:'',module_purpose:'',supplier:'',source_url:'',revision:'',license:'',converter:{name:'',version:'',command_reference:''},reviewer:'',approval_reference:'',intended_use:'',impact_assessment:'',udi_decision:'',applicability_rationale:''};}
function declarations(input,identities){
 const base=reviewDeclarationsTemplate();if(input===undefined)return base;
 if(new TextEncoder().encode(canonicalJson(input)).length>65536)throw Error('Annotations exceed 64 KiB.');
 if(!input||!['deepbom.review_declarations.v1',CONTEXT_SCHEMA].includes(input.schema)||Object.keys(input).some(k=>!Object.hasOwn(base,k))||(input.schema==='deepbom.review_declarations.v1'&&Object.hasOwn(input,'artifact_contexts')))throw Error('Unsupported review declarations. Use the declarations template.');
 const out={...base,...clone(input),schema:CONTEXT_SCHEMA};
 for(const [k,v] of Object.entries(out)){
  if(k==='artifact_contexts'){out[k]=validateArtifactContexts(v,identities);}
  else if(['trace_ids','converter'].includes(k)){
   if(!v||typeof v!=='object'||Array.isArray(v)||Object.keys(v).some(n=>!Object.hasOwn(base[k],n)))throw Error('Unknown declaration field.');
   out[k]={...base[k],...v};for(const s of Object.values(out[k]))if(typeof s!=='string'||s.length>4096)throw Error('Declarations require bounded text.');
  }else if(typeof v!=='string'||v.length>4096)throw Error('Declarations require bounded text.');
 }
 if(out.source_url&&!/^https:\/\/[^\s]+$/i.test(out.source_url))throw Error('Source URL must be an HTTPS declaration.');
 return out;
}
function expandSemanticDiff(entry){
 const d=entry?.document??entry;
 validateSemanticArtifactDiff(d);const entries=[entry],source=digest(d),name=entry.name||'diff.json';
 for(const [key,value]of [['weight_lineage',d.weight_lineage],['change_policy',d.change_policy]])if(value){
  if(key==='change_policy'){validateChangePolicyResult(value);if(value.baseline_sha256!==d.baseline.sha256||value.candidate_sha256!==d.candidate.sha256)throw Error('Gate does not bind the diff pair.');}
  else {validateWeightLineage(value);if(value.baseline.sha256!==d.baseline.sha256||value.candidate.sha256!==d.candidate.sha256)throw Error('Numerical receipt does not bind the diff pair.');}
  entries.push({name:name+'#'+key,document:value,container_sha256:source,container_pointer:'/'+key});
 }
 return entries;
}
export function expandReviewDocuments(documents){
 return documents.flatMap(entry=>{
  const d=entry?.document??entry;
  if(d.schema==='deepbom.receipt_chain.v1'){
   validateReceiptChain(d);const source=digest(d);return d.steps.map((s,i)=>({name:(entry.name||'chain.json')+'#steps/'+i+'/receipt',document:s.receipt,container_sha256:source,container_pointer:'/steps/'+i+'/receipt'}));
  }
  if(d.schema==='deepbom.semantic_artifact_diff.v1')return expandSemanticDiff(entry);
  if(d.schema!=='deepbom.comparison_session.v1')return [entry];
  if(!Array.isArray(d.entries)||!d.entries.length||d.entries.length>32)throw Error('Invalid comparison session.');
  const baseline=d.entries[0]?.receipt?.baseline?.sha256,candidate=d.entries[0]?.receipt?.candidate?.sha256;
  if(!hash.test(baseline||'')||!hash.test(candidate||'')||d.entries.some(e=>e?.receipt?.baseline?.sha256!==baseline||e?.receipt?.candidate?.sha256!==candidate))throw Error('A comparison session must bind one reference/candidate pair across all procedures.');
  if(d.changes?.semantic_diff&&(d.changes.semantic_diff.baseline?.sha256!==baseline||d.changes.semantic_diff.candidate?.sha256!==candidate))throw Error('Semantic differences do not bind the comparison pair.');
  const source=digest(d),name=entry.name||'comparison.json';
  const extracted=d.entries.map((e,i)=>({name:name+'#entries/'+i+'/receipt',document:e.receipt,container_sha256:source,container_pointer:'/entries/'+i+'/receipt'}));
  if(d.changes?.semantic_diff)extracted.push(...expandSemanticDiff({name:name+'#changes/semantic_diff',document:d.changes.semantic_diff,container_sha256:source,container_pointer:'/changes/semantic_diff'}));
  for(const [profile,result] of Object.entries(d.changes?.policies||{}))if(result){
   validateChangePolicyResult(result);
   if(result.policy.profile!==profile||d.entries.some(e=>e?.receipt?.baseline?.sha256!==result.baseline_sha256||e?.receipt?.candidate?.sha256!==result.candidate_sha256))throw Error('Change-policy result does not bind the comparison pair.');
   extracted.push({name:name+'#changes/policies/'+profile,document:result,container_sha256:source,container_pointer:'/changes/policies/'+profile});
  }
  return extracted;
 });
}
// Respect supplied order, deduplicate the same receipt, and avoid interpreting
// alternate procedures for one pair as successive versions unless the caller
// explicitly supplied those steps in a validated chain. Repeated artifacts are
// valid (e.g. an unchanged-file comparison) and do not erase a timeline.
export function reviewerReceiptChain(documents){
 const expanded=documents.map(entry=>expandReviewDocuments([entry]));
 const chains=documents.map(e=>e?.document??e).filter(d=>d.schema==='deepbom.receipt_chain.v1').map(d=>d.steps.map(s=>s.receipt.receipt_sha256));
 const explicit=new Set(chains.flat()),unique=new Map();
 for(const [i,entries]of expanded.entries()){
  const isChain=(documents[i]?.document??documents[i]).schema==='deepbom.receipt_chain.v1';
  for(const entry of entries){const receipt=entry?.document??entry;
   // A standalone duplicate cannot move a step out of its explicit chain.
   if(receipt.schema==='deepbom.weight_lineage.v1'&&(isChain||!explicit.has(receipt.receipt_sha256)))unique.set(receipt.receipt_sha256,receipt);
  }
 }
 const receipts=[...unique.values()];
 if(!receipts.length||receipts.length>128)return null;
 const positions=new Map(receipts.map((r,i)=>[r.receipt_sha256,i]));
 // Preserve every supplied adjacent parent link. Never infer a new order to
 // reconcile contradictory or reversed chain fragments.
 if(chains.some(ids=>ids.some((id,i)=>i>0&&positions.get(id)!==positions.get(ids[i-1])+1)))return null;
 const pairs=new Map();for(const receipt of receipts){const key=receipt.baseline.sha256+':'+receipt.candidate.sha256;const group=pairs.get(key)||[];group.push(receipt);pairs.set(key,group);}
 if([...pairs.values()].some(group=>group.length>1&&!chains.some(ids=>group.every(r=>ids.includes(r.receipt_sha256)))))return null;
 return linkReceipts(receipts);
}
export function buildReviewerRecord(documents,{declaration}={}){
 if(!Array.isArray(documents)||!documents.length||documents.length>64)throw Error('Select 1–64 evidence documents.');
 const sources=[],artifacts=new Map(),facts=[],changes=[],policies=[];const disclosure=createDisclosureReview();let totalBytes=0;
 for(const entry of documents){const document=entry?.document??entry;if(!document||typeof document!=='object'||Array.isArray(document))throw Error('Select a DEEPBOM evidence object, not an empty or scalar JSON value.');const bytes=new TextEncoder().encode(canonicalJson(entry?.document??entry)).length;totalBytes+=bytes;if(bytes>16*1024*1024||totalBytes>64*1024*1024)throw Error('Evidence limit: 16 MiB per file, 64 MiB total.');}
 const add=(s,group,label,value,kind,pointer,limitation='Artifact evidence only; no runtime or clinical conclusion.')=>facts.push({id:`fact-${facts.length+1}`,group,label,value:value??null,information_type:value==null?'gap':kind,method:'Projection of a validated source contract; embedded content digests checked when present',source:{document_sha256:s.sha256,json_pointer:pointer},limitation:value==null?'Not recorded in the supplied evidence.':limitation});
 const identify=(s,id,pointer,kind='observed')=>{
  if(!hash.test(id?.sha256||''))throw Error('A complete artifact SHA-256 is required for a review record.');
  const size=id.byte_length&&typeof id.byte_length==='object'?id.byte_length.decimal:id.byte_length??id.size??null;
  const byteLength=size==null?null:String(size);
  if(byteLength!==null&&!/^(0|[1-9][0-9]*)$/.test(byteLength))throw Error('Invalid artifact byte length.');
  const old=artifacts.get(id.sha256);
  if(old?.byte_length_decimal!=null&&byteLength!=null&&old.byte_length_decimal!==byteLength)throw Error('Conflicting byte lengths for the same artifact identity.');
  if(old?.format&&id.format&&old.format!==id.format)throw Error('Conflicting formats for the same artifact identity.');
  artifacts.set(id.sha256,{...old,byte_length_decimal:byteLength??old?.byte_length_decimal??null,...Object.fromEntries(Object.entries(id).filter(([,v])=>v!=null)),evidence_sources:[...new Set([...(old?.evidence_sources||[]),s.sha256])]});
  add(s,'A','Artifact identity',id,kind,pointer,'Identity recorded by the analyzer. Artifact bytes have not been re-read by this reviewer.');
 };
 for(const entry of expandReviewDocuments(documents)){
  const d=entry?.document??entry;
  const s={name:text(entry.name||'evidence.json',256),schema:d.schema||d.bomFormat||d.spdxVersion||'SPDX-3.0.1',sha256:digest(d),digest_scope:'canonical_complete_document',source_authentication:'not_established',container_sha256:entry.container_sha256??null,container_pointer:entry.container_pointer??null};
  if(sources.some(x=>x.sha256===s.sha256))continue;
  if(d.schema==='deepbom.artifact_evidence_envelope.v1'){
   const v=validateArtifactEvidenceEnvelope(d);if(!v.valid)throw Error(`Evidence envelope rejected: ${v.errors.join(', ')}`);
   identify(s,d.identity,'/identity');
   add(s,'A','Analyzer provenance',d.provenance,'declared','/provenance','Recorded producer identity; digest validity alone does not authenticate the analyzer or publisher.');
   add(s,'B','Input/output contracts',d.structured_details?.interface_contracts??d.interfaces,'observed',d.structured_details?.interface_contracts?'/structured_details/interface_contracts':'/interfaces','Serialized numerical contracts may include derivations. Preprocessing, labels and semantics remain declarations or gaps.');
   add(s,'C','Graph inventory',d.graph,'derived','/graph','Inventory and static calculations do not establish runtime execution.');
   add(s,'E','Publisher and license declarations',d.metadata,'declared','/metadata','Embedded metadata does not authenticate a supplier or establish license rights.');
   add(s,'G','External-file evidence',d.external_files,'observed','/external_files','An empty list is not a whole-system integrity or dependency guarantee.');
   for(const [i,f] of (d.findings||[]).entries())add(s,f.finding_kind==='evidence_gap'?'H':'D',text(f.title),{id:f.id,summary:text(f.summary),severity:f.severity,status:f.status,source_evidence_class:f.evidence_class},'derived',`/findings/${i}`,'Analyzer finding for review, not a clinical hazard, probability or risk score.');
   add(s,'H','Assessment coverage',d.capabilities,'derived','/capabilities','Partial, unsupported and unassessed capabilities require separate evidence.');
   add(s,'G','Format-specific evidence',d.format_extensions,'derived','/format_extensions','Keep each nested evidence class and limitation; no installed runtime product/version is inferred.');
   disclosure.scan(s,d.metadata,'/metadata');
   for(const [i,parameter] of (d.interfaces?.parameters||[]).entries())disclosure.scan(s,parameter.tensor_name,`/interfaces/parameters/${i}/tensor_name`);
   for(const side of ['inputs','outputs'])for(const [i,port]of (d.structured_details?.interface_contracts?.[side]||[]).entries())disclosure.scan(s,port.name,`/structured_details/interface_contracts/${side}/${i}/name`);
  }else if(d.schema==='deepbom.artifact_ir.v2'){
   validateArtifactEvidenceIr(d);identify(s,d.artifact,'/artifact');
   add(s,'C','Serialized graph scope',{status:d.graph.status,operators:d.graph.executable_graph_status==='serialized_artifact_graph'?d.graph.operators.length:null,scopes:d.graph.executable_graph_status==='serialized_artifact_graph'?d.graph.scopes.length:null},'observed','/graph','Not-serialized graphs are not reconstructed from names.');
   add(s,'D','Storage encodings',[...new Set(d.storage_topology.objects.map(x=>x.dtype).filter(Boolean))],'observed','/storage_topology/objects');
   add(s,'D','Quantization assessment',d.quantization_contracts.status,'derived','/quantization_contracts/status');
   add(s,'E','Conversion evidence',d.lineage_evidence,'declared','/lineage_evidence','Conversion declarations and arithmetic consistency are not proof of historical ancestry.');
   add(s,'H','Completeness',d.completeness,'derived','/completeness');
   for(const [i,o] of d.graph.operators.entries())disclosure.scan(s,o.name,`/graph/operators/${i}/name`);
   for(const [i,o] of d.graph.values.entries())disclosure.scan(s,o.name,`/graph/values/${i}/name`);
   add(s,'B','Serialized graph interfaces',{inputs:d.graph.inputs,outputs:d.graph.outputs},'observed','/graph','Value references identify serialized ports, not unused/debug status or clinical semantics.');
   add(s,'G','Artifact members',d.artifact_members,'observed','/artifact_members','Use member identities only in their recorded verification scope. Unresolved external members remain gaps.');
   for(const [i,o] of d.storage_topology.objects.entries())disclosure.scan(s,o.name,`/storage_topology/objects/${i}/name`);
  }else if(d.schema==='deepbom.weight_lineage.v1'){
   validateWeightLineage(d);identify(s,d.baseline,'/baseline');identify(s,d.candidate,'/candidate');
   changes.push({source_sha256:s.sha256,receipt_sha256:d.receipt_sha256,reference_sha256:d.baseline.sha256,candidate_sha256:d.candidate.sha256,status:d.status,method:d.hypothesis.method,coverage:clone(d.coverage),history:'not_established_by_comparison'});
   add(s,'F','Numerical procedure result',{status:d.status,method:d.hypothesis.method,coverage:d.coverage},'derived','/coverage',d.interpretation_boundary);
   add(s,'H','Unassessed numerical records',d.tensors.filter(x=>['not_assessed','unmatched'].includes(x.status)).map(x=>({candidate:x.candidate,reason:x.reason})),'gap','/tensors','These records do not establish agreement or a defect.');
  }else if(d.schema==='deepbom.semantic_artifact_diff.v1'){
   validateSemanticArtifactDiff(d);identify(s,d.baseline,'/baseline');identify(s,d.candidate,'/candidate');
   add(s,'F','Structural and interface differences',d.graph_delta,'derived','/graph_delta',d.interpretation_boundary);
   add(s,'F','Storage differences',d.storage_delta,'derived','/storage_delta');
  }else if(d.schema==='deepbom.change_policy_result.v1'){
   validateChangePolicyResult(d);identify(s,{sha256:d.baseline_sha256},'/baseline_sha256');identify(s,{sha256:d.candidate_sha256},'/candidate_sha256');
   policies.push({source_sha256:s.sha256,...clone(d)});
   add(s,'F','Recorded change-scope gate',{policy:d.policy,decision:d.decision,status:d.status,checks:d.checks},'derived','/checks','Saved technical policy result; no rerun, legal substantial-modification decision or release authorization.');
  }else if(d.bomFormat||d.spdxVersion||d['@graph']){
   const bom=reviewerBom(d);if(!bom)throw Error('Supported inventory inputs are CycloneDX 1.7, SPDX 2.3 and SPDX 3.0.1.');
   for(const row of bom.rows){
    if(!hash.test(row.identity.sha256||'')){add(s,'H','Model BOM identity lacks a complete SHA-256',null,'gap',row.pointer);continue;}
    identify(s,row.identity,row.pointer,'declared');
    const claim={supplier:row.supplier,license:row.license,revision:row.revision,purl:row.purl,source_urls:row.source_urls};
    const artifact=artifacts.get(row.identity.sha256);
    artifact.declaration_sources??=[];
    artifact.declaration_sources.push({...claim,source:{document_sha256:s.sha256,json_pointer:row.pointer}});
    // Preserve conflicting source declarations rather than making input order an authority decision.
    for(const field of ['supplier','license','revision','purl']){
     const values=new Map(artifact.declaration_sources.filter(c=>c[field]!=null).map(c=>[canonicalJson(c[field]),c[field]]));
     if(values.size===1)artifact[field+'_declared']=[...values.values()][0];else delete artifact[field+'_declared'];
    }
    add(s,'E','BOM model declaration',claim,'declared',row.pointer,'Schema validation is not supplier authentication, license verification or a model-byte comparison.');
   }
   if(!bom.rows.length)add(s,'H','No explicitly identified AI/model package in this BOM',null,'gap','');
  }else throw Error('Select a DEEPBOM evidence envelope, Artifact IR, semantic diff, comparison session, receipt chain, gate result, model BOM or numerical receipt. Other JSON is not accepted as verified evidence.');
  sources.push(s);
 }
 const declared=declarations(declaration,new Set(artifacts.keys()));
 const declarationSource={name:'declarations.json',schema:declared.schema,sha256:digest(declared),digest_scope:'canonical_complete_document',source_authentication:'not_established',container_sha256:null,container_pointer:null};
 if(declared.artifact_contexts.length){
  sources.push(declarationSource);
  for(const [i,context]of declared.artifact_contexts.entries()){
   add(declarationSource,'E','Artifact-bound module declaration',context,'declared',`/artifact_contexts/${i}`,'Organization declaration, not medical-device qualification or an observed installed runtime.');
   if(context.runtimes.length)add(declarationSource,'G','Declared runtime dependencies',context.runtimes,'declared',`/artifact_contexts/${i}/runtimes`,'Not inferred from format/opset. Confirm against the actual deployment and runtime SBOM before vulnerability assessment.');
  }
 }
 const body={schema:REVIEW_RECORD_SCHEMA,renderer:{name:'DEEPBOM evidence reviewer',version:ANALYZER_SEMANTIC_VERSION,projection_version:'1.2.0',role:'projection_only_not_original_analyzer'},sources,artifacts:[...artifacts.values()],facts,changes,policies,disclosure_review:disclosure.result(),declarations:{information_type:'declared',scope:'Review-context annotations only; not verified artifact fields or modifications to source receipts.',values:declared},crosswalk:REVIEW_CROSSWALK,organization_decisions:{applicability:null,medical_device_class:null,soup_status:null,safety_impact:null,udi_decision:null,risk_acceptability:null,release_authorization:null},boundary:REVIEW_BOUNDARY};
 return sealReviewerRecord(body);
}

export function attachReviewerFileChecks(record,checks){
 record=copyCheckedReviewerRecord(record);
 if(!Array.isArray(checks)||checks.length>64)throw Error('At most 64 original files can be checked.');
 const identities=new Map(record.artifacts.map(a=>[a.sha256,a]));
 const checked=checks.map(c=>{
  if(!hash.test(c.sha256||'')||typeof c.filename!=='string'||!Number.isSafeInteger(c.bytes)||c.bytes<0)throw Error('Invalid original-file check.');
  return {filename:c.filename,bytes:c.bytes,sha256:c.sha256,status:!identities.has(c.sha256)?'not_bound_by_this_record':identities.get(c.sha256).byte_length_decimal!=null&&identities.get(c.sha256).byte_length_decimal!==String(c.bytes)?'recorded_size_mismatch':'matches_recorded_artifact',information_type:'observed',method:'Streaming SHA-256 over all bytes of the locally selected file',boundary:'Byte identity only; no parser rerun, source authentication or approval.'};
 });
 const {record_sha256,...body}=record;
 return sealReviewerRecord({...body,file_checks:checked});
}
