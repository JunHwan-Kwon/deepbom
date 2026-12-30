import {truncateText} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
const pointer = value => String(value).replaceAll('~', '~0').replaceAll('/', '~1');
// Bounded review of selected serialized fields. This is not a secret classifier.
export function createDisclosureReview({maxNodes=12000,maxString=8192,maxDepth=10}={}) {
  const candidates=[]; let count=0, limited=false;
  function scan(source, value, path, depth=0) {
    if (count >= maxNodes || depth > maxDepth) { limited=true; return; }
    count++;
    if (typeof value === 'string') {
      const v=truncateText(value,maxString); if(value.length>maxString)limited=true;
      const categories=[];
      if (/(?:\/(?:home|Users|mnt|workspace|tmp|var|opt)\/[^\s]+|[A-Za-z]:\\(?:Users|work|Temp)[^\s]*|\\\\[\w.-]+\\[^\s]+)/.test(v)) categories.push('Local path');
      if (/[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}/.test(v)) categories.push('Email-like string');
      if (/\b(?:localhost|[\w-]+\.(?:internal|local|corp))\b/i.test(v)) categories.push('Internal-host-like string');
      if (/https?:\/\//i.test(v)) categories.push('URL');
      for(const category of categories)candidates.push({category,information_type:'derived',source:{document_sha256:source.sha256,json_pointer:path},value_sha256:sha256TextHex(v),hash_scope:value.length>maxString?'scanned_prefix':'complete_string',display:'Value withheld; inspect this location in your local source.',limitation:'Pattern match in a serialized string is a review candidate, not a secret, vulnerability or policy failure.'});
    } else if(value && typeof value==='object') {
      for(const [key,child] of Object.entries(value)) { if(count>=maxNodes){limited=true;break;} scan(source,child,`${path}/${pointer(key)}`,depth+1); }
    }
  }
  return {scan,result:()=>({candidates,scan_limited:limited,fields_visited:count,scope:'Selected serialized metadata, interface, node and tensor names only; no payload or binary scan. Producer/version values are declarations. Parsing does not determine encryption at rest, unused outputs or confidential meaning.',raw_values_included:false})};
}
