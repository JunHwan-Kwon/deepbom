import {truncateText} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
const pointer = value => String(value).replaceAll('~', '~0').replaceAll('/', '~1');
const PATH=/(?:^|[\s"'`=(])(?:\/(?!\/)[^\s<>"'`]+|[A-Za-z]:[\\/][^\s<>"'`]+|\\\\[^\s<>"'`]+)/;
const CREDENTIAL=/(?:\b(?:hf_|gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b|\bAKIA[A-Z0-9]{16}\b|\bsk-[A-Za-z0-9_-]{16,}\b|\bxox[baprs]-[A-Za-z0-9-]{10,}\b|\b[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b|-----BEGIN (?:[A-Z]+ )*(?:PRIVATE KEY|CERTIFICATE|PUBLIC KEY)-----)/;
function highEntropy(value){
 for(const token of value.match(/[A-Za-z0-9_+\/=.-]{32,512}/g)||[]){
  // Long hashes and ordinary identifiers are not automatically credentials.
  if(/^[a-f0-9-]+$/i.test(token)||/^https?:\/\//.test(token)||![/[a-z]/,/[A-Z]/,/[0-9]/].every(r=>r.test(token)))continue;
  const counts=new Map();for(const c of token)counts.set(c,(counts.get(c)||0)+1);
  const entropy=[...counts.values()].reduce((sum,n)=>sum-n/token.length*Math.log2(n/token.length),0);
  if(entropy>=4.3)return true;
 }
 return false;
}
export function disclosureCategories(value){
 const categories=[];
 if(PATH.test(value))categories.push('Local path');
 if(/[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}/.test(value))categories.push('Email-like string');
 if(/\b(?:localhost|[\w-]+\.(?:internal|local|corp))\b/i.test(value))categories.push('Internal-host-like string');
 if(CREDENTIAL.test(value)||highEntropy(value))categories.push('Credential-like string');
 if(/https?:\/\//i.test(value))categories.push('URL');
 return categories;
}
// Display projections withhold candidates. Original source JSON is preserved
// separately and must be reviewed before sharing a complete evidence bundle.
export function disclosureSafeText(value){
 const text=String(value),categories=disclosureCategories(text).filter(c=>c!=='URL');
 return categories.length?`[Value withheld: ${categories.join(', ')}; SHA-256 ${sha256TextHex(text)}]`:text;
}
// Bounded review of selected serialized fields. This is not a secret classifier.
export function createDisclosureReview({maxNodes=12000,maxString=8192,maxDepth=10}={}) {
  const candidates=[]; let count=0, limited=false;
  function scan(source, value, path, depth=0) {
    if (count >= maxNodes || depth > maxDepth) { limited=true; return; }
    count++;
    if (typeof value === 'string') {
      const v=truncateText(value,maxString); if(value.length>maxString)limited=true;
      const categories=disclosureCategories(v);
      for(const category of categories)candidates.push({category,information_type:'derived',source:{document_sha256:source.sha256,json_pointer:path},value_sha256:sha256TextHex(v),hash_scope:value.length>maxString?'scanned_prefix':'complete_string',display:'Value withheld; inspect this location in your local source.',limitation:'Pattern match in a serialized string is a review candidate, not a secret, vulnerability or policy failure.'});
    } else if(value && typeof value==='object') {
      for(const [key,child] of Object.entries(value)) { if(count>=maxNodes){limited=true;break;} scan(source,child,`${path}/${pointer(key)}`,depth+1); }
    }
  }
  return {scan,result:()=>({candidates,scan_limited:limited,fields_visited:count,scope:'Selected serialized metadata, interface, node and tensor names only; no payload or binary scan. Producer/version values are declarations. Parsing does not determine encryption at rest, unused outputs or confidential meaning.',raw_values_included:false})};
}
