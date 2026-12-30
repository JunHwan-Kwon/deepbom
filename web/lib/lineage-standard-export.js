import {validateReceiptChain} from './receipt-chain.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
import {ANALYZER_SEMANTIC_VERSION} from './app-config.js';
import {spdxFilePurposePackage} from './spdx-artifact-export.js';
import {SPDX_30_CONTEXT} from './spdx-30-artifact-export.js';
const boundary='Relationships are caller declarations, bound to checked receipt contents and artifact identities. Hash continuity does not prove historical ancestry, chronology, training, publisher identity or successful conversion.';
export function lineageStandardBom(chain,{format='cyclonedx',relations,generatedAt=new Date().toISOString()}={}){
 validateReceiptChain(chain);
 if(chain.status==='broken')throw Error('Repair the broken artifact links before exporting a lineage BOM.');
 if(!Array.isArray(relations)||relations.length!==chain.steps.length)throw Error('Declare one relationship and its source for every step; continuity alone is not ancestry.');
 const edges=relations.map((r,i)=>{
  if(!r||!['descendant','variant'].includes(r.relationship)||typeof r.source!=='string'||!r.source.trim()||r.source.length>2048||typeof r.notes!=='string'||r.notes.length>4096)throw Error('Each relationship needs descendant or variant, a source (1–2048 characters), and notes (up to 4096 characters).');
  const receipt=chain.steps[i].receipt;if(receipt.baseline.sha256===receipt.candidate.sha256)throw Error('Identical artifacts cannot declare an ancestry or variant edge.');
  return {from:receipt.baseline.sha256,to:receipt.candidate.sha256,relationship:r.relationship,source:r.source,notes:r.notes,receipt_sha256:receipt.receipt_sha256};
 });
 const artifacts=new Map();for(const {receipt:r}of chain.steps)for(const a of [r.baseline,r.candidate])if(!artifacts.has(a.sha256))artifacts.set(a.sha256,a);
 // A repeated earlier artifact would create a directed ancestry cycle.
 const visited=new Set([edges[0].from]);for(const e of edges){if(visited.has(e.to))throw Error('A lineage export cannot contain an ancestry cycle.');visited.add(e.to);}
 const created=new Date(generatedAt).toISOString(),key=sha256TextHex(canonicalJson({chain:chain.chain_sha256,edges,created,format,version:ANALYZER_SEMANTIC_VERSION})),name=a=>a.filename||a.name||a.sha256;
 const note=e=>canonicalJson({evidence_class:'declared',...e,boundary});
 if(format==='cyclonedx'){
  const component=a=>({type:'machine-learning-model',name:name(a),hashes:[{alg:'SHA-256',content:a.sha256}]});
  const components=[...artifacts.values()].map(a=>({'bom-ref':`urn:sha256:${a.sha256}`,...component(a)}));
  for(const e of edges){const child=components.find(c=>c['bom-ref']===`urn:sha256:${e.to}`);child.pedigree={...(e.relationship==='variant'?{variants:[component(artifacts.get(e.from))]}:{ancestors:[component(artifacts.get(e.from))]}),notes:note(e)};}
  return {bomFormat:'CycloneDX',specVersion:'1.7',version:1,serialNumber:`urn:uuid:${key.slice(0,8)}-${key.slice(8,12)}-4${key.slice(13,16)}-a${key.slice(17,20)}-${key.slice(20,32)}`,metadata:{timestamp:created,tools:{components:[{type:'application',name:'DEEPBOM',version:ANALYZER_SEMANTIC_VERSION}]}},components,properties:[{name:'deepbom:lineage:boundary',value:boundary},{name:'deepbom:lineage:chain_sha256',value:chain.chain_sha256}]};
 }
 if(format==='spdx'){
  const id=h=>'SPDXRef-'+h;
  return {spdxVersion:'SPDX-2.3',dataLicense:'CC0-1.0',SPDXID:'SPDXRef-DOCUMENT',name:'DEEPBOM declared model lineage',documentNamespace:`https://deepbom.org/spdx/lineage/${key}`,creationInfo:{created:created.replace(/\.\d{3}Z$/,'Z'),creators:[`Tool: DEEPBOM-${ANALYZER_SEMANTIC_VERSION}`]},packages:[...artifacts].map(([sha256,a])=>spdxFilePurposePackage({id:id(sha256),name:name(a),sha256})),relationships:[...artifacts.keys()].map(h=>({spdxElementId:'SPDXRef-DOCUMENT',relationshipType:'DESCRIBES',relatedSpdxElement:id(h)})).concat(edges.map(e=>({spdxElementId:id(e.to),relationshipType:e.relationship==='variant'?'VARIANT_OF':'DESCENDANT_OF',relatedSpdxElement:id(e.from),comment:note(e)}))),comment:boundary};
 }
 if(format!=='spdx-3.0.1')throw Error('Select cyclonedx, spdx or spdx-3.0.1.');
 const base=`https://deepbom.org/spdx/lineage/${key}/`,id=h=>base+h,creationInfo='_:creation';
 const graph=[{type:'CreationInfo','@id':creationInfo,specVersion:'3.0.1',created:created.replace(/\.\d{3}Z$/,'Z'),createdBy:[id('tool')]},{type:'SoftwareAgent',spdxId:id('tool'),creationInfo,name:`DEEPBOM-${ANALYZER_SEMANTIC_VERSION}`},{type:'simplelicensing_LicenseExpression',spdxId:id('license'),creationInfo,simplelicensing_licenseExpression:'CC0-1.0'}];
 for(const[h,a]of artifacts)graph.push({type:'software_Package',spdxId:id(h),creationInfo,name:name(a),software_primaryPurpose:'model',verifiedUsing:[{type:'Hash',algorithm:'sha256',hashValue:h}],comment:'Model artifact; AI-profile mandatory supplier and release declarations are not invented.'});
 for(const [i,e]of edges.entries())graph.push({type:'Relationship',spdxId:id('edge-'+i),creationInfo,from:id(e.relationship==='variant'?e.from:e.to),to:[id(e.relationship==='variant'?e.to:e.from)],relationshipType:e.relationship==='variant'?'hasVariant':'descendantOf',completeness:'noAssertion',comment:note(e)});
 graph.push({type:'SpdxDocument',spdxId:id('document'),creationInfo,name:'DEEPBOM declared model lineage',dataLicense:id('license'),profileConformance:['core','software','simpleLicensing'],rootElement:[...artifacts.keys()].map(id),element:graph.filter(r=>r.spdxId).map(r=>r.spdxId),comment:boundary});
 return {'@context':SPDX_30_CONTEXT,'@graph':graph};
}
