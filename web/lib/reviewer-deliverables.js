import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
import {artifactContext} from './reviewer-context.js';
const SHA256=/^[a-f0-9]{64}$/;
const digest=value=>sha256TextHex(canonicalJson(value));
const source=fact=>({...fact.source,information_type:fact.information_type});
function bound(record,schema,payload) {
  const body={schema,review_record_sha256:record.record_sha256,renderer:record.renderer,...payload};
  const bytes=canonicalJson(body);
  return {...JSON.parse(bytes),document_sha256:sha256TextHex(bytes)};
}
export function reviewReleaseManifest(record) {
  const artifacts=record.artifacts.map(a=>({filename:a.filename??null,sha256:a.sha256,byte_length_decimal:a.byte_length_decimal??null,source_documents:a.evidence_sources,local_file_checks:(record.file_checks||[]).filter(c=>c.sha256===a.sha256),approval:'not_established'}));
  const supporting=[];
  for(const fact of record.facts){
    const rows=fact.label==='External-file evidence'?fact.value:fact.label==='Artifact members'?fact.value?.members:null;
    if(!Array.isArray(rows))continue;
    for(const [i,row]of rows.entries()){
      if(row.id==='artifact:primary')continue;
      supporting.push({path:row.path??null,sha256:SHA256.test(row.sha256??'')?row.sha256:null,verification:row.verification_status??row.verification??'not_recorded',source:{...source(fact),json_pointer:fact.source.json_pointer+(fact.label==='Artifact members'?'/members':'')+'/'+i},approval:'not_established'});
    }
  }
  return bound(record,'deepbom.release_identity_manifest.v1',{artifacts,supporting_files:supporting,completeness:'only_members_recorded_in_supplied_evidence',signature:'not_signed',boundary:'Candidate expected identities for organization review, not approved deployment values. Original-file checks are separate. Missing members and hashes remain gaps. No complete-product integrity or secure delivery claim. Authenticate the approved manifest through your organization before use.'});
}
export function reviewScopePlan(record) {
  return bound(record,'deepbom.predetermined_change_attachment.v1',{
    declarations:record.declarations,
    assessments:record.policies.map(p=>({reference_sha256:p.baseline_sha256,candidate_sha256:p.candidate_sha256,policy:p.policy,policy_sha256:p.policy_sha256,result_sha256:p.result_sha256,decision:p.decision,status:p.status,checks:p.checks,source_sha256:p.source_sha256})),
    organization_completion:{approved_plan_reference:null,initial_conformity_assessment_reference:null,continuing_learning_applicability:null,performance_acceptance_evidence:null,legal_change_assessment:null,approval:null},
    boundary:'Technical attachment for a declared change plan, including Annex IV 2(f) when applicable. This exports saved policy assessments; it does not rerun them. Article 43(4) has a continuing-learning scope. PASS does not establish legal applicability, substantial-modification status, UDI assignment, FDA PCCP approval or authorization to release.'
  });
}
export function reviewLogFingerprints(record) {
  return bound(record,'deepbom.model_log_identity.v1',{identities:record.artifacts.map(a=>({artifact_sha256:a.sha256,display_prefix:a.sha256.slice(0,12),format:a.format??null,receipt_sha256:record.changes.filter(c=>[c.reference_sha256,c.candidate_sha256].includes(a.sha256)).map(c=>c.receipt_sha256),context_declared:artifactContext(record,a.sha256)})),boundary:'Log the full artifact SHA-256 and receipt digest. A display prefix is not unique or suitable for verification. This is a correlation payload, not an Article 12 runtime event log or an incident report.'});
}
export function reviewThreatInputs(record) {
  const topics=[
    ['Spoofing','An unapproved file is presented as the approved model',['A','E'],'Compare to independently approved full hashes; authenticate the approval source.'],
    ['Tampering','File or supporting member changes during conversion, packaging or delivery',['A','F','G'],'Review numerical scope and file checks; separately verify the deployed loader rejects changed members.'],
    ['Repudiation','Build or approval attribution is disputed',['E','F'],'Retain authenticated organization build and approval records; content hashes alone do not identify an author.'],
    ['Information disclosure','Serialized metadata or model interfaces expose information',['B','E','G'],'Review located string candidates and outputs in the local source; determine confidentiality in product context.'],
    ['Denial of service','Malformed or oversized input prevents processing',['C','G','H'],'Run bounded malformed-input tests in an isolated environment; static inventory does not establish loader robustness.'],
    ['Elevation of privilege','Custom execution or external-file paths broaden the execution surface',['C','G','H'],'Review custom operators, permissions and external-file controls in the deployed runtime.'],
  ];
  return bound(record,'deepbom.model_threat_inputs.v1',{rows:topics.map(([stride,scenario,groups,review])=>({stride,scenario,evidence:record.facts.filter(f=>groups.includes(f.group)).map(f=>({label:f.label,...source(f)})),review_activity:review,product_context:null,impact:null,likelihood:null,control_owner:null,effectiveness_test:null,risk_acceptability:null})),boundary:'STRIDE review prompts and evidence references, not established threats, clinical harms, vulnerability findings, risk scores or a completed security assessment.'});
}
export function reviewInventoryBom(record) {
  const components=[],dependencies=[],runtimes=new Map(),key=record.record_sha256;
  const property=(name,value)=>({name:'deepbom:review:'+name,value:typeof value==='string'?value:canonicalJson(value)});
  for(const a of record.artifacts){
    const ref='urn:sha256:'+a.sha256,context=artifactContext(record,a.sha256);
    components.push({'bom-ref':ref,type:'machine-learning-model',name:a.filename||a.sha256,hashes:[{alg:'SHA-256',content:a.sha256}],properties:[property('identity_scope','Identity copied from source evidence; not a fresh file check.'),property('source_documents',a.evidence_sources),...(a.declaration_sources?.length?[property('source_declarations',a.declaration_sources)]:[]),...(context?[property('context_declared',context)]:[])]});
    const dependsOn=[];
    for(const runtime of context?.runtimes??[]){
      const runtimeRef='urn:deepbom:declared-runtime:'+digest(runtime);dependsOn.push(runtimeRef);
      if(!runtimes.has(runtimeRef))runtimes.set(runtimeRef,{'bom-ref':runtimeRef,type:'library',name:runtime.name,...(runtime.version?{version:runtime.version}:{}),...(runtime.purl?{purl:runtime.purl}:{}),properties:[property('information_type','declared'),property('source_reference',runtime.source_reference),property('scope','User-declared deployment dependency; no installation, version compatibility, vulnerability or VEX determination.')]});
    }
    // Omit an empty dependency entry: its absence is not proof of no dependencies.
    if(dependsOn.length)dependencies.push({ref,dependsOn});
  }
  return {bomFormat:'CycloneDX',specVersion:'1.7',version:1,serialNumber:`urn:uuid:${key.slice(0,8)}-${key.slice(8,12)}-4${key.slice(13,16)}-a${key.slice(17,20)}-${key.slice(20,32)}`,metadata:{tools:{components:[{type:'application',name:record.renderer.name,version:record.renderer.version}]}},components:[...components,...runtimes.values()],...(dependencies.length?{dependencies}:{}),properties:[property('record_sha256',key),property('boundary','Selected model inventory with optional organization-declared modules and runtime dependencies. Not a complete product SBOM, license conclusion, medical-device classification or conformity assessment.')]};
}
export function reviewerDeliverables(record) {
  return {'release-identities.json':reviewReleaseManifest(record),'predetermined-change.json':reviewScopePlan(record),'log-identities.json':reviewLogFingerprints(record),'threat-inputs.json':reviewThreatInputs(record),'model-inventory.cdx.json':reviewInventoryBom(record)};
}
