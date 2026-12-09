import {replaceSpdxDocumentIdentity} from './spdx-document-identity.js';
import validateCdx from './bom-validators/cyclonedx-1.7.js';
import validateSpdx2 from './bom-validators/spdx-2.3.js';
import validateSpdx3 from './bom-validators/spdx-3.0.1.js';
import {validateBomSemantics} from './bom-input-semantics.js';
import {decodeBomInput,validateAuthoring} from './bom-authoring-source.js';
import {componentPropertyReconciliationKind} from './deepbom-property-taxonomy.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
export const BOM_INPUT_SCHEMA='deepbom.bom_input.v1';
export const BOM_INPUT_LIMIT=2*1024*1024;
export const BOM_STANDARDS=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'];
const validators={'cyclonedx-1.7':validateCdx,'spdx-2.3':validateSpdx2,'spdx-3.0.1':validateSpdx3};
const object=v=>v!==null&&typeof v==='object'&&!Array.isArray(v);
const fail=message=>{throw Error(`BOM input: ${message}`);};
const reservedProperty=name=>typeof name==='string'&&(name.startsWith('deepbom:')||componentPropertyReconciliationKind(name)==='artifact_observation');
function bounded(value){let count=0;const seen=new Set();function visit(v,depth){
 if(++count>100000||depth>64)fail('document exceeds the node/depth bound');
 if(typeof v==='number'&&(!Number.isFinite(v)||(Number.isInteger(v)&&!Number.isSafeInteger(v))))fail('non-finite or unsafe integer; use the standard field representation');
 if(['undefined','function','symbol','bigint'].includes(typeof v))fail('only JSON values are accepted');
 if(!v||typeof v!=='object')return;if(seen.has(v))fail('cyclic input');seen.add(v);
 for(const [key,child]of Object.entries(v)){if(['__proto__','prototype','constructor'].includes(key))fail(`reserved object key ${key}`);visit(child,depth+1);}seen.delete(v);
 }visit(value,0);}
export function parseBomInput(value){
 if(typeof value==='string'){if(new TextEncoder().encode(value).length>BOM_INPUT_LIMIT)fail('input exceeds 2 MiB');value=decodeBomInput(value);}
 if(!object(value))fail('expected an object');bounded(value);
 if(new TextEncoder().encode(JSON.stringify(value)).length>BOM_INPUT_LIMIT)fail('input exceeds 2 MiB');
 const allowed=new Set(['schema','standard','artifact_sha256','artifact_set_sha256','source','subject','document','ai_package','authoring']);
 for(const key of Object.keys(value))if(!allowed.has(key))fail(`unknown input field ${key}`);
 if(value.schema!==BOM_INPUT_SCHEMA||!BOM_STANDARDS.includes(value.standard))fail('unsupported schema or standard version');
 if(!/^[a-f0-9]{64}$/.test(value.artifact_sha256||''))fail('artifact_sha256 is required');
 if(value.artifact_set_sha256!==null&&!/^[a-f0-9]{64}$/.test(value.artifact_set_sha256||''))fail('artifact_set_sha256 must be a digest or explicit null');
 if(!object(value.source)||typeof value.source.name!=='string'||!value.source.name.trim())fail('source.name must identify the supplied declaration');
 for(const key of Object.keys(value.source))if(!['name','uri'].includes(key))fail(`unknown source field ${key}`);
 if(value.source.uri!==undefined&&value.source.uri!==null){try{if(!['https:','http:','urn:'].includes(new URL(value.source.uri).protocol))throw Error();}catch{fail('source.uri must be an absolute http(s) or urn identifier');}}
 if(!object(value.subject)||!object(value.document))fail('subject and document must be objects');
 if(value.ai_package!==undefined&&value.standard!=='spdx-3.0.1')fail('ai_package requires SPDX 3.0.1');
 if(value.ai_package!==undefined){
  const ai=value.ai_package;if(!object(ai))fail('ai_package must be an object');
  for(const k of Object.keys(ai))if(!['source','releaseTime','packageVersion','downloadLocation','suppliedBy'].includes(k))fail(`unknown ai_package field ${k}`);
  for(const k of ['source','releaseTime','packageVersion','downloadLocation'])if(typeof ai[k]!=='string'||!ai[k].trim())fail(`ai_package.${k} is required`);
  if(!object(ai.suppliedBy)||!['Person','Organization','SoftwareAgent'].includes(ai.suppliedBy.type)||typeof ai.suppliedBy.name!=='string'||!ai.suppliedBy.name.trim())fail('ai_package.suppliedBy requires type and name');
  for(const k of Object.keys(ai.suppliedBy))if(!['type','name'].includes(k))fail(`unknown supplier field ${k}`);
  try{if(!['http:','https:'].includes(new URL(ai.downloadLocation).protocol))throw Error();}catch{fail('AI downloadLocation must be an absolute HTTP(S) URL');}
 }
 validateAuthoring(value);
 return structuredClone(value);
}
export function bindBomInput(value,envelope,standard){
 const input=parseBomInput(value);
 if(input.standard!==standard)fail('input standard differs from the selected output');
 if(input.ai_package&&envelope.metadata?.model_version&&input.ai_package.packageVersion!==envelope.metadata.model_version)fail('AI package version conflicts with serialized model version');
 if(input.artifact_sha256!==envelope.identity.sha256)fail('artifact SHA-256 mismatch');
 if(input.artifact_set_sha256!==(envelope.artifact_set?.artifact_set_sha256||null))fail('artifact-set SHA-256 mismatch');
 return input;
}
export function bomInputTemplate(envelope,standard){
 if(!BOM_STANDARDS.includes(standard))fail('unsupported standard');
 return {schema:BOM_INPUT_SCHEMA,standard,artifact_sha256:envelope.identity.sha256,artifact_set_sha256:envelope.artifact_set?.artifact_set_sha256||null,source:{name:'',uri:null},subject:{},document:{}};
}
export function validateStandardBom(document,standard){
 bounded(document);const validate=validators[standard];if(!validate)fail('unsupported standard');
 if(!validate(document))fail(`official ${standard} schema: ${JSON.stringify(validate.errors.filter(e=>!(e.keyword==='const'&&String(e.params?.allowedValue).startsWith('Not a '))).slice(0,8)).slice(0,3000)}`);
 validateBomSemantics(document,standard);return document;
}
function subjectFor(doc,standard,sha){
 if(standard==='cyclonedx-1.7')return doc.metadata.component;
 if(standard==='spdx-2.3')return doc.packages.find(p=>p.checksums?.some(h=>h.algorithm==='SHA256'&&h.checksumValue===sha));
 return doc['@graph'].find(p=>['software_Package','ai_AIPackage'].includes(p.type)&&p.verifiedUsing?.some(h=>h.algorithm==='sha256'&&h.hashValue===sha));
}
function merge(target,patch,here,changes,protectedPaths){
 for(const [key,value]of Object.entries(patch)){
  const pointer=`${here}/${key.replaceAll('~','~0').replaceAll('/','~1')}`;
  if(protectedPaths.has(pointer))fail(`read-only observed/generated field ${pointer}`);
  if(key==='signature')fail('signatures cannot be copied onto a modified BOM; sign the completed export externally');
  if(key==='name'&&reservedProperty(value))fail('DEEPBOM observation properties are reserved');
  const prior=target[key];
  if(prior===undefined){target[key]=structuredClone(value);changes.push(pointer);continue;}
  if(canonicalJson(prior)===canonicalJson(value))continue;
  if(object(prior)&&object(value)){merge(prior,value,pointer,changes,protectedPaths);continue;}
  if(Array.isArray(prior)&&Array.isArray(value)){
   for(const item of value)if(!prior.some(p=>canonicalJson(p)===canonicalJson(item))){prior.push(structuredClone(item));changes.push(`${pointer}/${prior.length-1}`);}continue;
  }
  if(prior==='NOASSERTION'&&here==='/subject'&&['downloadLocation','licenseConcluded','copyrightText'].includes(key)){
   target[key]=structuredClone(value);changes.push(pointer);continue;
  }
  fail(`declaration conflicts with existing evidence at ${pointer}`);
 }
}
function assertDeclarationKeys(value){
 if(!value||typeof value!=='object')return;
 if(Array.isArray(value)){value.forEach(assertDeclarationKeys);return;}
 for(const [key,child]of Object.entries(value)){
  if(key==='signature')fail('sign the completed BOM externally; copied signatures are invalid after modification');
  if(key==='name'&&reservedProperty(child))fail('DEEPBOM observation properties are reserved');
  assertDeclarationKeys(child);
 }
}
function replaceSymbols(value,symbols){
 if(typeof value==='string'&&Object.hasOwn(symbols,value))return symbols[value];
 if(Array.isArray(value))return value.map(v=>replaceSymbols(v,symbols));
 if(object(value))return Object.fromEntries(Object.entries(value).map(([k,v])=>[k,replaceSymbols(v,symbols)]));return value;
}
export function applyBomInput(document,value,envelope){
 const parsed=parseBomInput(value),input=bindBomInput(parsed,envelope,parsed.standard),standard=input.standard;
 const doc=structuredClone(document),subject=subjectFor(doc,standard,input.artifact_sha256);if(!subject)fail('generated subject was not found');
 const subjectId=subject['bom-ref']||subject.SPDXID||subject.spdxId;
 const root=standard==='spdx-3.0.1'?doc['@graph'].find(r=>r.type==='SpdxDocument'):null;
 if(root)replaceSpdxDocumentIdentity(doc,`${root.spdxId}/declared-${sha256TextHex(canonicalJson(input))}`);
 const symbols={'urn:deepbom:subject':subjectId,'urn:deepbom:document':root?.spdxId||doc.SPDXID||doc.serialNumber,'urn:deepbom:creation-info':subject.creationInfo||'', 'urn:deepbom:creator':doc['@graph']?.find(r=>r.type==='CreationInfo')?.createdBy[0]||''};
 const patch=replaceSymbols(input,symbols),changes=[];
 assertDeclarationKeys(patch.subject);assertDeclarationKeys(patch.document);
 const protectedPaths=new Set(['/subject/bom-ref','/subject/SPDXID','/subject/spdxId','/subject/type','/subject/creationInfo','/subject/hashes','/subject/checksums','/subject/verifiedUsing','/subject/filesAnalyzed','/subject/evidence','/subject/modelCard/modelParameters/inputs','/subject/modelCard/modelParameters/outputs','/subject/primaryPackagePurpose','/subject/software_primaryPurpose','/document/$schema','/document/bomFormat','/document/specVersion','/document/serialNumber','/document/version','/document/spdxVersion','/document/SPDXID','/document/dataLicense','/document/documentNamespace','/document/creationInfo','/document/@context','/document/metadata/component']);
 if(standard==='spdx-3.0.1')replaceUnknownLicenses(doc,patch.document,subjectId,root);
 merge(subject,patch.subject,'/subject',changes,protectedPaths);merge(doc,patch.document,'/document',changes,protectedPaths);
 const receipt={schema:'deepbom.bom_input_receipt.v1',standard,artifact_sha256:input.artifact_sha256,artifact_set_sha256:input.artifact_set_sha256,source:input.source,input_canonical_sha256:sha256TextHex(canonicalJson(input)),evidence_class:'DECLARED_UNVERIFIED',imported_paths:changes,input,boundary:'Imported declarations are schema-checked and identity-bound. Their truth, authorship, licensing conclusions, training history and measured outcomes are not established by artifact bytes.'};
 if(standard==='cyclonedx-1.7'){
  (doc.properties||=[]).push({name:'deepbom:bomInput',value:canonicalJson(receipt)});
  const id=sha256TextHex(canonicalJson(doc)).slice(0,32);doc.serialNumber=`urn:uuid:${id.slice(0,8)}-${id.slice(8,12)}-4${id.slice(13,16)}-8${id.slice(17,20)}-${id.slice(20)}`;
 }else if(standard==='spdx-2.3'){
  (doc.annotations||=[]).push({annotationDate:doc.creationInfo.created,annotationType:'OTHER',annotator:doc.creationInfo.creators.find(s=>s.startsWith('Tool:'))||doc.creationInfo.creators[0],comment:canonicalJson(receipt)});
  doc.documentNamespace=`https://deepbom.org/spdx/${sha256TextHex(canonicalJson(doc))}`;
 }else{
  doc['@graph'].push({type:'Annotation',spdxId:`${root.spdxId}/input-${receipt.input_canonical_sha256}`,creationInfo:subject.creationInfo,subject:subjectId,annotationType:'other',contentType:'application/json',statement:canonicalJson(receipt)});
  root.element=[...new Set([...root.element,...doc['@graph'].filter(r=>r.spdxId).map(r=>r.spdxId)])];
 }
 return validateStandardBom(doc,standard);
}

function replaceUnknownLicenses(doc,patch,subjectId,root){
 for(const row of patch['@graph']||[]){
  if(row.type!=='Relationship'||row.from!==subjectId||!['hasDeclaredLicense','hasConcludedLicense'].includes(row.relationshipType))continue;
  const old=doc['@graph'].find(r=>r.type==='Relationship'&&r.from===subjectId&&r.relationshipType===row.relationshipType);
  if(!old)continue;
  if(old.to.length!==1||old.to[0]!=='https://spdx.org/rdf/3.0.1/terms/ExpandedLicensing/NoAssertionLicense')fail('license declaration conflicts with observed/generated license evidence');
  doc['@graph']=doc['@graph'].filter(r=>r!==old);root.element=root.element.filter(id=>id!==old.spdxId);
 }
}
