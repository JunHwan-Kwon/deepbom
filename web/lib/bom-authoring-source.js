import {parseStrictJson} from './strict-json.js';
import {sha256TextHex} from './sha256-sync.js';
const fail=message=>{throw Error('BOM authoring: '+message)};
const record=v=>v&&typeof v==='object'&&!Array.isArray(v);
export function decodeBomInput(value){
 if(typeof value!=='string')return value;
 if(value.trimStart().startsWith('{'))return parseStrictJson(value,'BOM input');
 const pattern=/^```deepbom-bom-input[ \t]*\r?\n([\s\S]*?)^```[ \t]*\r?$/gm;
 const matches=[...value.matchAll(pattern)];
 if(matches.length!==1)fail('SOURCES.md must contain exactly one fenced deepbom-bom-input JSON block. Ask your agent to fill the artifact-bound template from the listed sources.');
 const input=parseStrictJson(matches[0][1],'BOM authoring block');
 if(!record(input))fail('declaration block must be an object');
 const profile=(value.slice(0,matches[0].index)+value.slice(matches[0].index+matches[0][0].length)).trim();
 if(!profile||new TextEncoder().encode(profile).length>65536)fail('source profile must contain 1–65536 UTF-8 bytes');
 if(input.authoring!==undefined&&!record(input.authoring))fail('authoring must be an object');
 const supplied=input.authoring||{};
 if(supplied.source_profile!==undefined&&supplied.source_profile!==profile)fail('embedded source profile differs from the Markdown');
 if(supplied.source_profile_sha256!==undefined&&supplied.source_profile_sha256!==sha256TextHex(profile))fail('source profile SHA-256 mismatch');
 input.authoring={...supplied,source_profile:profile,source_profile_sha256:sha256TextHex(profile)};
 return input;
}
export function validateAuthoring(input){
 const a=input.authoring;if(a===undefined)return;
 if(!record(a))fail('authoring must be an object');
 for(const key of Object.keys(a))if(!['source_profile','source_profile_sha256','claim_sources','unresolved'].includes(key))fail('unknown authoring field '+key);
 if(a.source_profile!==undefined){
  if(typeof a.source_profile!=='string'||!a.source_profile.trim()||new TextEncoder().encode(a.source_profile).length>65536)fail('invalid source_profile');
  if(a.source_profile_sha256!==sha256TextHex(a.source_profile))fail('source profile SHA-256 mismatch');
 }else if(a.source_profile_sha256!==undefined)fail('source_profile_sha256 requires source_profile');
 if(!Array.isArray(a.claim_sources)||a.claim_sources.length>10000||!Array.isArray(a.unresolved)||a.unresolved.length>10000)fail('claim_sources and unresolved arrays are required');
 const pointers=[];
 for(const row of a.claim_sources){
  if(!record(row)||Object.keys(row).some(k=>!['input_pointer','source','revision_or_sha256','locator','claim','status'].includes(k)))fail('invalid claim source record');
  for(const key of ['input_pointer','source','locator','claim'])if(typeof row[key]!=='string'||!row[key].trim())fail('claim source requires '+key);
  if(row.status!=='DECLARED_UNVERIFIED'||!(row.revision_or_sha256===null||(typeof row.revision_or_sha256==='string'&&row.revision_or_sha256.trim())))fail('claim must remain DECLARED_UNVERIFIED with explicit revision or null');
  if(!/^\/(subject|document|ai_package)\//.test(row.input_pointer)||/~(?![01])/.test(row.input_pointer))fail('claim must identify a native declaration JSON Pointer');
  let v=input;for(const key of row.input_pointer.slice(1).split('/').map(k=>k.replaceAll('~1','/').replaceAll('~0','~'))){if(!v||typeof v!=='object'||!Object.hasOwn(v,key))fail('unresolved claim pointer '+row.input_pointer);v=v[key]}
  pointers.push(row.input_pointer);
 }
 for(const row of a.unresolved)if(!record(row)||Object.keys(row).some(k=>!['claim','reason'].includes(k))||typeof row.claim!=='string'||!row.claim.trim()||typeof row.reason!=='string'||!row.reason.trim())fail('unresolved entries require claim and reason');
 const visit=(v,p)=>{const entries=v&&typeof v==='object'?Object.entries(v):null;if(entries?.length){for(const [key,child]of entries)visit(child,p+'/'+key.replaceAll('~','~0').replaceAll('/','~1'));}else if(!pointers.some(ref=>p===ref||p.startsWith(ref+'/')))fail('missing source record for '+p)};
 for(const key of ['subject','document','ai_package'])if(input[key]&&Object.keys(input[key]).length)visit(input[key],'/'+key);
}
export function bomSourceProfile(input){
 const declaration=structuredClone(input);declaration.authoring={claim_sources:[],unresolved:[]};
 return '# AI BOM source profile\n\n- Organization:\n- Model release:\n- Publisher source URLs or local documents:\n- Guide edition:\n\nAsk your agent to read these sources and fill the declaration below. Preserve the\nartifact hashes. Add a claim_sources record for every supplied native field,\nwith input_pointer, source, revision_or_sha256 (or null), locator, claim and\nstatus DECLARED_UNVERIFIED. List missing evidence in unresolved. No model code\nis executed, and links do not establish publisher authenticity.\n\n```deepbom-bom-input\n'+JSON.stringify(declaration,null,2)+'\n```\n';
}
