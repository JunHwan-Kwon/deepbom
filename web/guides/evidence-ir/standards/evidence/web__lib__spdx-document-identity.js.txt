import {SPDX_IDENTITY_TERMS} from './bom-validators/spdx-identity-terms.js';

const terms=new Set(['@id',...SPDX_IDENTITY_TERMS]);
// The pinned compact context defines which strings are RDF references.
// Never replace literal comments, URLs or embedded evidence JSON.
export function replaceSpdxDocumentIdentity(document,next) {
  const root=document['@graph']?.find(row=>row.type==='SpdxDocument');
  if(!root||typeof next!=='string'||!next)throw Error('SPDX document identity is required');
  const previous=root.spdxId;
  function visit(value){
    if(!value||typeof value!=='object')return;
    if(Array.isArray(value)){value.forEach(visit);return;}
    for(const [key,child]of Object.entries(value)){
      if(key==='@context')continue;
      if(terms.has(key)){
        if(child===previous)value[key]=next;
        else if(Array.isArray(child))value[key]=child.map(item=>item===previous?next:item);
      }
      visit(value[key]);
    }
  }
  visit(document['@graph']);
  return root;
}
