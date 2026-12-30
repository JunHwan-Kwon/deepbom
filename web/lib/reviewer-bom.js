import {validateStandardBom} from './bom-input.js';
import {parseStrictJson} from './metadata-model-adapters.js';
import {validateArtifactEvidenceEnvelope} from './artifact-evidence-envelope.js';
import {canonicalJson} from './report-utils.js';
// A BOM is a supplied declaration, even when schema-valid and hash-bearing.
export function reviewerBom(document){
 const standard=document?.bomFormat==='CycloneDX'&&document.specVersion==='1.7'?'cyclonedx-1.7':document?.spdxVersion==='SPDX-2.3'?'spdx-2.3':Array.isArray(document?.['@graph'])?'spdx-3.0.1':null;
 if(!standard)return null;
 validateStandardBom(document,standard);
 const rows=[];
 const declaredSha256=(checks,algorithm,value)=>{
  const values=[...new Set((checks??[]).filter(algorithm).map(check=>value(check).toLowerCase()))];
  if(values.length>1)throw Error('A model BOM component declares conflicting SHA-256 identities. Resolve the source declarations before review.');
  return values[0];
 };
 const normalizeIdentity=identity=>({...identity,sha256:typeof identity.sha256==='string'?identity.sha256.toLowerCase():identity.sha256});
 const push=(component,pointer,identity,supplier,license,revision)=>{
  const purl=component.purl??component.externalRefs?.find(r=>r.referenceType==='purl')?.referenceLocator??component.externalIdentifier?.find(r=>r.externalIdentifierType==='packageURL')?.identifier??null;
  const source_urls=(component.externalReferences??[]).filter(r=>['website','distribution','distribution-intake','vcs'].includes(r.type)).map(r=>r.url);
  if(component.downloadLocation&&!['NONE','NOASSERTION'].includes(component.downloadLocation))source_urls.push(component.downloadLocation);
  if(component.software_downloadLocation)source_urls.push(component.software_downloadLocation);
  rows.push({pointer,identity:normalizeIdentity(identity),supplier,license,revision,purl,source_urls:[...new Set(source_urls)]});
 };
 if(standard==='cyclonedx-1.7'){
  const visit=(c,p)=>{if(!c)return;if(c.type==='machine-learning-model')push(c,p,{sha256:declaredSha256(c.hashes,h=>h.alg==='SHA-256',h=>h.content),filename:c.name,format:null},c.supplier?.name??c.manufacturer?.name??null,c.licenses??null,c.version??null);for(const [i,child]of(c.components||[]).entries())visit(child,p+'/components/'+i);};
  visit(document.metadata?.component,'/metadata/component');for(const [i,c]of(document.components||[]).entries())visit(c,'/components/'+i);
 }else if(standard==='spdx-2.3'){
  // SPDX 2.3 has no MODEL package purpose. Use the explicit, validated
  // DEEPBOM artifact annotation; never infer AI identity from a file extension.
  const modelIdentities=new Set();
  for(const annotation of document.annotations??[]){
   let declaration;try{declaration=parseStrictJson(annotation.comment);}catch{continue;}
   if(declaration?.schema!=='deepbom.spdx_artifact_annotation.v1')continue;
   const envelope=declaration.evidence_envelope;
   if(!validateArtifactEvidenceEnvelope(envelope).valid||declaration.evidence_envelope_sha256!==envelope.envelope_sha256||canonicalJson(declaration.identity??null)!==canonicalJson(envelope.identity))throw Error('SPDX model annotation does not match its evidence envelope.');
   modelIdentities.add(envelope.identity.sha256);
  }
  const matched=new Set();
  for(const [i,c]of(document.packages||[]).entries()){
   if(!c.checksums?.some(h=>h.algorithm==='SHA256'&&modelIdentities.has(h.checksumValue.toLowerCase())))continue;
   const sha256=declaredSha256(c.checksums,h=>h.algorithm==='SHA256',h=>h.checksumValue);matched.add(sha256);
   push(c,'/packages/'+i,{sha256,filename:c.packageFileName||c.name,format:null},c.supplier??null,c.licenseDeclared??null,c.versionInfo??null);
  }
  if([...modelIdentities].some(hash=>!matched.has(hash)))throw Error('SPDX model annotation does not bind a package SHA-256.');
 }else{
  for(const [i,c]of document['@graph'].entries())if(c.type==='ai_AIPackage'||c.software_primaryPurpose==='model')push(c,'/@graph/'+i,{sha256:declaredSha256(c.verifiedUsing,h=>h.algorithm==='sha256',h=>h.hashValue),filename:c.name,format:null},c.software_suppliedBy??null,c.software_declaredLicense??null,c.software_packageVersion??null);
 }
 return {standard,rows};
}
