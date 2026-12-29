import {createHash} from 'node:crypto';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
const licenses=JSON.parse(await readFile(new URL('../reference/cyclonedx/1.7/spdx.schema.json',import.meta.url)));
const licenseIds=new Map(licenses.enum.map(id=>[id.toLowerCase(),id]));
const publication=JSON.parse(await readFile(new URL('../config/library-bom-publication.v1.json',import.meta.url)));
// Preserve the actual publication producer across unrelated application releases.
const version=publication.exporter_version;
if(!/^\d+[.]\d+[.]\d+$/.test(version))throw Error('Invalid library publication exporter version');
const raw='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/';
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
function uuid(name){
 const hash=createHash('sha1').update(Buffer.from('6ba7b8119dad11d180b400c04fd430c8','hex')).update(name).digest();
 hash[6]=(hash[6]&15)|80;hash[8]=(hash[8]&63)|128;
 const h=hash.subarray(0,16).toString('hex');return `urn:uuid:${h.slice(0,8)}-${h.slice(8,12)}-${h.slice(12,16)}-${h.slice(16,20)}-${h.slice(20)}`;
}
export function enrichLibraryBom(original,row,{sourceSha256,sourceUrl}){
 const bom=structuredClone(original),component=bom.metadata?.component;
 if(!component)throw Error('Library BOM must retain its primary component');
 const property=(name,value)=>{component.properties??=[];component.properties=component.properties.filter(p=>p.name!==name);component.properties.push({name,value:String(value)});};
 const license=typeof row.license==='string'?row.license.trim():'';
 if(license&&!['NOASSERTION','unknown'].includes(license)){
  const id=licenseIds.get(license.toLowerCase());component.licenses=[{license:id?{id}:{name:license}}];
  property('deepbom:license_basis','Publisher declaration; no independent license or redistribution-rights assessment.');
 }else property('deepbom:license_status','Not recorded; no license inferred.');
 let source;try{source=new URL(row.source);}catch{}
 if(source?.hostname==='huggingface.co'){
  const [owner,name]=source.pathname.split('/').filter(Boolean);
  if(owner&&name){
   component.publisher=owner;
   component.supplier={name:owner,url:[`https://huggingface.co/${encodeURIComponent(owner)}`]};
   property('deepbom:supplier_basis','Hugging Face distribution repository owner; not a verified manufacturer identity.');
   component.purl=`pkg:huggingface/${encodeURIComponent(owner)}/${encodeURIComponent(name)}${/^[a-f0-9]{40}$/i.test(row.revision)?'@'+row.revision.toLowerCase():''}${row.artifact_file?'#'+row.artifact_file.split('/').map(encodeURIComponent).join('/'):''}`;
  }
 }else property('deepbom:supplier_status','No independently identified supplier recorded in this inventory.');
 if(!component.purl&&row.artifact_sha256)component.purl=`pkg:generic/${encodeURIComponent(row.title)}@sha256-${row.artifact_sha256}`;
 if(row.artifact_sha256&&!component.hashes?.some(h=>h.alg==='SHA-256'))component.hashes=[...(component.hashes||[]),{alg:'SHA-256',content:row.artifact_sha256}];
 if(bom.metadata.timestamp)property('deepbom:source_bom_timestamp',bom.metadata.timestamp);
 property('deepbom:source_bom_sha256',sourceSha256);
 property('deepbom:publication_scope','Metadata projection of a recorded model inventory; not a complete software dependency SBOM or compliance determination. Publication timestamp is not an analysis timestamp.');
 bom.metadata.timestamp=publication.timestamp;
 const tool={type:'application',name:'DEEPBOM library metadata exporter',version,purl:`pkg:npm/deepbom@${version}`};
 const previous=bom.metadata.tools;
 bom.metadata.tools={components:[...(Array.isArray(previous)?previous.map(t=>({type:'application',name:t.name||'Recorded source exporter',...(t.version?{version:t.version}:{})})):(previous?.components||[])),tool],...(previous?.services?{services:previous.services}:{})};
 bom.externalReferences=[...(bom.externalReferences||[]),{type:'bom',url:sourceUrl,hashes:[{alg:'SHA-256',content:sourceSha256}]}];
 delete bom.serialNumber;const serial=uuid(JSON.stringify(bom));return {...bom,serialNumber:serial};
}
export async function publishLibraryBom(row,{check=false}={}){
 const source=row.bom;if(!source)return;
 const local=source.startsWith(raw)?source.slice(raw.length):source.startsWith('/')?'web'+source:null;
 if(!local||local.split('/').includes('..'))throw Error('Unbound library BOM source: '+source);
 const bytes=await readFile(local),bom=enrichLibraryBom(JSON.parse(bytes),row,{sourceSha256:digest(bytes),sourceUrl:source.startsWith('/')?'https://deepbom.org'+source:source});
 const out=JSON.stringify(bom)+'\n',url='/search/data/boms/'+digest(out)+'.cdx.json',file='web'+url;
 if(check){if(await readFile(file,'utf8')!==out)throw Error('Stale library BOM '+row.id);}else{await mkdir('web/search/data/boms',{recursive:true});await writeFile(file,out);}
 row.bom=url;row.bom_source=source;
}
