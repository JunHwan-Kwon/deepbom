import {cycloneDxSerialNumber} from "./cyclonedx-identity.js";
import {replaceSpdxDocumentIdentity} from './spdx-document-identity.js';
import {sha256BytesHex,sha256TextHex} from './sha256-sync.js';

export const EXTENDED_EVIDENCE_SCHEMA='deepbom.bom_extended_evidence.v1';
const PROPERTY='deepbom:extendedEvidence';
const encoder=new TextEncoder(),decoder=new TextDecoder('utf-8',{fatal:true});
const clone=v=>JSON.parse(JSON.stringify(v));
function ownJson(text){try{const v=JSON.parse(text);return Boolean(v&&typeof v==='object'&&(String(v.schema||'').startsWith('deepbom.')||Object.hasOwn(v,'upstream_sha256')));}catch{return false;}}
function base64(bytes){let s='';for(let i=0;i<bytes.length;i+=32768)s+=String.fromCharCode(...bytes.subarray(i,i+32768));return btoa(s);}
function unbase64(text){if(typeof text!=='string'||text.length%4||!/^[A-Za-z0-9+/]*={0,2}$/.test(text))throw Error('Invalid evidence base64');return Uint8Array.from(atob(text),c=>c.charCodeAt(0));}

// This projects DEEPBOM-authored documents, not arbitrary third-party BOMs.
// Native identities, declarations, relationships and human-readable boundaries survive.
export function standardBom(document){
 const out=clone(document);
 function visit(value){
  if(!value||typeof value!=='object')return;
  if(Array.isArray(value)){value.forEach(visit);return;}
  if(Array.isArray(value.properties)){value.properties=value.properties.filter(p=>!String(p.name).startsWith('deepbom:'));if(!value.properties.length)delete value.properties;}
  for(const key of ['sourceInfo','software_sourceInfo','comment'])if(typeof value[key]==='string'&&ownJson(value[key]))delete value[key];
  if(Array.isArray(value.annotations)){value.annotations=value.annotations.filter(a=>!ownJson(a.comment));if(!value.annotations.length)delete value.annotations;}
  if(value.contents?.attachment?.contentType==='application/json'){
   const a=value.contents.attachment;
   try{const text=a.encoding==='base64'?decoder.decode(unbase64(a.content)):a.content;if(ownJson(text)){delete value.contents.attachment;if(!Object.keys(value.contents).length)delete value.contents;}}catch{ /* An unrelated attachment is preserved. */ }
  }
  Object.values(value).forEach(visit);
 }
 visit(out);
 if(out['@graph']){
  const removed=new Set(out['@graph'].filter(n=>n.type==='Annotation'&&ownJson(n.statement)).map(n=>n.spdxId));
  out['@graph']=out['@graph'].filter(n=>!removed.has(n.spdxId));
  for(const n of out['@graph'])if(Array.isArray(n.element))n.element=n.element.filter(id=>!removed.has(id));
  const doc=out['@graph'].find(n=>n.type==='SpdxDocument');if(doc)replaceSpdxDocumentIdentity(out,`https://deepbom.org/spdx/standard/${sha256TextHex(JSON.stringify(out))}`);
 }
 // A projection is a new document. Component and file identifiers remain stable.
 if(out.bomFormat==='CycloneDX')renewCycloneDxIdentity(out,'standard');
 if(out.spdxVersion==='SPDX-2.3')out.documentNamespace=`https://deepbom.org/spdx/standard/${sha256TextHex(JSON.stringify(out))}`;
 return out;
}

export async function encodeEvidenceBlock(value,{name='analysis'}={}){
 const bytes=encoder.encode(JSON.stringify(value));
 const zipped=new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());
 return {name,media_type:'application/json',encoding:'gzip+base64',sha256:sha256BytesHex(bytes),byte_length:bytes.length,compressed_sha256:sha256BytesHex(zipped),content:base64(zipped)};
}
export async function decodeEvidenceBlock(block,{maxBytes=256*1024**2}={}){
 if(block?.encoding!=='gzip+base64'||block.media_type!=='application/json'||!Number.isSafeInteger(block.byte_length)||block.byte_length<0||block.byte_length>maxBytes)throw Error('Invalid or oversized evidence block');
 if(block.content?.length>maxBytes*2)throw Error('Compressed evidence exceeds limit');
 const zipped=unbase64(block.content);if(sha256BytesHex(zipped)!==block.compressed_sha256)throw Error('Compressed evidence hash mismatch');
 const reader=new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip')).getReader(),chunks=[];let size=0;
 try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>block.byte_length||size>maxBytes)throw Error('Decoded evidence exceeds declared size');chunks.push(value);}}finally{await reader.cancel().catch(()=>{});}
 if(size!==block.byte_length)throw Error('Decoded evidence size mismatch');
 const bytes=new Uint8Array(size);let offset=0;for(const c of chunks){bytes.set(c,offset);offset+=c.length;}
 if(sha256BytesHex(bytes)!==block.sha256)throw Error('Decoded evidence hash mismatch');
 return JSON.parse(decoder.decode(bytes));
}
export function embeddedEvidence(document){
 const values=document.bomFormat==='CycloneDX'?(document.properties||[]).filter(p=>p.name===PROPERTY).map(p=>p.value):document.spdxVersion==='SPDX-2.3'?(document.annotations||[]).map(a=>a.comment):(document['@graph']||[]).filter(n=>n.type==='Annotation').map(n=>n.statement);
 const found=[];for(const value of values){try{const obj=JSON.parse(value);if(obj.schema===EXTENDED_EVIDENCE_SCHEMA)found.push(obj);}catch{}}
 if(found.length!==1)throw Error('Expected exactly one DEEPBOM Extended evidence record');return found[0];
}
export function attachExtendedEvidence(document,payload){
 if(payload?.schema!==EXTENDED_EVIDENCE_SCHEMA||!Array.isArray(payload.blocks)||!payload.blocks.length)throw Error('Complete evidence blocks are required');
 const out=clone(document),text=JSON.stringify(payload);
 if(out.bomFormat==='CycloneDX'){
  out.properties=[...(out.properties||[]).filter(p=>p.name!==PROPERTY),{name:PROPERTY,value:text}];renewCycloneDxIdentity(out,'extended');
 }else if(out.spdxVersion==='SPDX-2.3'){
  out.annotations=[...(out.annotations||[]),{annotationDate:out.creationInfo.created,annotationType:'OTHER',annotator:'Tool: DEEPBOM',comment:text}];
  out.documentNamespace=`https://deepbom.org/spdx/extended/${sha256TextHex(JSON.stringify(out))}`;
 }else if(Array.isArray(out['@graph'])){
  const graph=out['@graph'],doc=graph.find(n=>n.type==='SpdxDocument');if(!doc?.rootElement?.[0])throw Error('SPDX document root is required');
  const node={type:'Annotation',spdxId:`https://deepbom.org/evidence/extended/${sha256TextHex(text)}`,creationInfo:doc.creationInfo,subject:doc.rootElement[0],annotationType:'other',contentType:'application/json',statement:text};
  graph.push(node);doc.element=[...(doc.element||[]),node.spdxId];
  replaceSpdxDocumentIdentity(out,`https://deepbom.org/spdx/extended/${sha256TextHex(JSON.stringify(out))}`);
 }else throw Error('Unsupported BOM format');
 return out;
}
export async function buildBomVariant(document,{variant='standard',analysis,evidence=null}={}){
 if(!['standard','extended'].includes(variant))throw Error('BOM variant must be standard or extended');
 const standard=standardBom(document);if(variant==='standard')return standard;
 if(!analysis||typeof analysis!=='object')throw Error('Extended export requires the complete, unfiltered analysis JSON');
 const block=await encodeEvidenceBlock({analysis,evidence,source_bom:document});
 return attachExtendedEvidence(document,{schema:EXTENDED_EVIDENCE_SCHEMA,scope:'All JSON fields produced by this analysis run; unperformed checks remain unassessed. Original model weights are not embedded.',blocks:[block]});
}

function renewCycloneDxIdentity(document,variant){
 delete document.serialNumber;
 document.serialNumber=cycloneDxSerialNumber({artifactSha256:sha256TextHex(JSON.stringify(document)),profile:`deepbom.bom.${variant}.v1`});
}
