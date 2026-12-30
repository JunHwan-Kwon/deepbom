import {canonicalTask,matchingTasks,tasksForEntry} from './model-task.js';
// Alphabetic family names may appear inside compound names; sizes match exactly.
const words = value => String(value || '').normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+(?:\.[\p{L}\p{N}]+)*/gu) || [];
export function matchesModelQuery(value, query) {
  const terms = words(query), tokens = words(value);
  return terms.every(term => tokens.some(token => /^\d+(?:\.\d+)?[bmk]$/.test(term) ? token === term : (token.startsWith(term) || (/^\p{L}{3,}$/u.test(term) && token.includes(term)))));
}

// Suggestions are an explicit recovery action, never a relaxed search result.
export function suggestModelQueries(entries, query, limit=3) {
  const terms=words(query).filter(t=>!/^\d+(?:\.\d+)?[bmk]$/.test(t));
  if(!terms.length)return [];
  const oneEdit=(a,b)=>{
    if(a.length<4||Math.abs(a.length-b.length)>1)return false;
    let i=0,j=0,edits=0;
    while(i<a.length&&j<b.length){if(a[i]===b[j]){i++;j++;continue;}if(++edits>1)return false;if(a.length>=b.length)i++;if(b.length>=a.length)j++;}
    return edits+(a.length-i)+(b.length-j)<=1;
  };
  // Family tokens commonly end in a version (mobilenetv2). Compare the
  // alphabetic family stem as well as the complete token; never fuzz sizes.
  const near=(term,token)=>oneEdit(term,token)||(/^[a-z]+$/.test(term)&&oneEdit(term,token.match(/^[a-z]+/)?.[0]?.replace(/v$/, '')||''));
  const best=new Map();
  for(const entry of entries){
    if(entry.kind==='guide')continue;
    const tokens=words(entry.title),score=terms.reduce((sum,term)=>sum+Math.max(0,...tokens.map(t=>t===term?3:t.startsWith(term)?2:near(term,t)?1:0)),0);
    if(score<terms.length||!terms.every(term=>tokens.some(t=>t.startsWith(term)||near(term,t))))continue;
    if(!best.has(entry.title)||score>best.get(entry.title).score)best.set(entry.title,{title:entry.title,score});
  }
  return [...best.values()].sort((a,b)=>b.score-a.score||a.title.localeCompare(b.title)).slice(0,limit).map(row=>row.title);
}

// Published task declarations are distinct from operator or shape observations.
export const declaredTask=canonicalTask;

// Small explicit grammar: unsupported requirements stay visible, never disappear.
export function parseModelQuery(value){
 const raw=String(value||'').trim(),input=/^huggingface\.co\//i.test(raw)?'https://'+raw:raw,digest=input.replace(/^sha-?256\s*:\s*/i,'');
 if(/^[a-f0-9]{64}$/i.test(digest))return {kind:'identity',digest:digest.toLowerCase(),terms:[],filters:[]};
 if(/^[a-f0-9]{8,63}$/i.test(digest))return {kind:'identity-prefix',digest:digest.toLowerCase(),terms:[],filters:[]};
 if(/^https?:\/\//i.test(input)){
  try{const url=new URL(input);if(url.protocol!=='https:'||url.hostname!=='huggingface.co'||url.username||url.password)throw Error();const parts=url.pathname.split('/').filter(Boolean);if(parts.length<2)throw Error();return {kind:'hub',repository:parts.slice(0,2).join('/'),url:url.href,terms:[],filters:[]};}catch{return {kind:'unsupported',reason:'Use a public https://huggingface.co/owner/model URL, a SHA-256 digest, or search terms.',terms:[],filters:[]};}
 }
 const filters=[],terms=[];
 const normalized=input.toLowerCase().replace(/\b(vision language action|vision language|video text to text|image text to text|visual question answering|face detection|image classification|text classification|token classification|object detection|image segmentation|text generation|feature extraction|speech recognition|depth estimation|mask generation|keypoint detection|voice activity detection)\b/g,phrase=>phrase==='speech recognition'?'automatic-speech-recognition':phrase.replaceAll(' ','-')).replace(/\btask\s*:\s*/g,'task:').replace(/\b(under|below|less than|at most|up to|over|above|more than|at least)\s+(\d+(?:\.\d+)?)\s*(kib|mib|gib|kb|mb|gb)\b/g, (_, phrase, amount, unit) => ({under:'<',below:'<','less than':'<','at most':'<=','up to':'<=',over:'>',above:'>','more than':'>','at least':'>='}[phrase])+amount+unit).replace(/\blicen[cs]e\s*:\s*/g,'license:');
 const tokens=normalized.replace(/([<>]=?)\s+(\d)/g,'$1$2').replace(/(\d)\s+(mib|mb|gib|gb|kib|kb)\b/g,'$1$2').split(/\s+/).filter(Boolean);
 for(const token of tokens){
  const prefixed=/^(?:declared-)?task:/.test(token),task=canonicalTask(token.replace(/^(?:declared-)?task:/,''));
  if(task||prefixed){const value=task||token.replace(/^(?:declared-)?task:/,''),basis=token.startsWith('declared-task:')?'declared':'any';filters.push({key:value?'tasks':'unsupported',value,basis,label:`${basis==='declared'?'declared task':'task'}: ${value||'(supply a task)'}`});continue;}
  const size=token.match(/^(<=|>=|<|>)(\d+(?:\.\d+)?)(kb|mb|gb|kib|mib|gib)$/);
  if(size&&Number.isFinite(Number(size[2])*1e9)){filters.push({key:'bytes',op:size[1],value:Number(size[2])*({kb:1e3,mb:1e6,gb:1e9,kib:1024,mib:1048576,gib:1073741824}[size[3]]),label:token});continue;}
  if(/^(onnx|tflite|gguf|safetensors)$/.test(token)){filters.push({key:'format',value:token,label:token});continue;}
  if(/^(u?int[248]|fp(8|16|32)|bf16)$/.test(token)){filters.push({key:'storage',value:token,label:token==='int8'?'8-bit integer storage present (INT8 or UINT8)':`${token} storage present`});continue;}
  const license=token.replace(/^license:/,'');
  if(token.startsWith('license:')||/^(apache|apache-2\.0|mit|bsd-[23]-clause)$/.test(token)){const id=license==='apache'?'apache-2.0':license;if(id)filters.push({key:'license',value:id,label:`declared license: ${id}`});else filters.push({key:'unsupported',value:token,label:'license: (supply an identifier)'});continue;}
  if(/^(depthwise|qdq|custom-op)$/.test(token)){filters.push({key:'patterns',value:token,label:`${token} pattern present`});continue;}
  if(/^(?:\d+[x×]){1,3}\d+$/.test(token)){filters.push({key:'inputs',value:token.split(/[x×]/).map(Number),label:`input dimensions include ${token}`});continue;}
  if(/^(nnapi|xnnpack|per-channel|per-axis|gqa|swiglu)$/.test(token)){filters.push({key:'unsupported',value:token,label:token});continue;}
  terms.push(token);
 }
 return {kind:filters.length?'properties':'text',terms,filters};
}
export function matchModelEntry(entry,query){
 if(query.kind==='unsupported')return 'no';
 if(query.kind==='identity')return entry.artifact_sha256===query.digest?'match':'no';
 if(query.kind==='identity-prefix')return entry.artifact_sha256?.startsWith(query.digest)?'match':'no';
 if(query.kind==='hub')return entry.title.toLowerCase()===query.repository.toLowerCase()?'match':'no';
 if(!matchesModelQuery(`${entry.title} ${entry.variant||''} ${entry.artifact_file||''} ${entry.description||''} ${entry.keywords||''} ${(entry.facts?.dtypes||[]).join(' ')}`,query.terms.join(' ')))return 'no';
 let unknown=false;
 for(const f of query.filters){
  if(entry.kind==='guide')return 'no';
  if(f.key==='unsupported'){unknown=true;continue;}
  if(f.key==='tasks'){
   if(matchingTasks(entry,f).length)continue;
   if(!tasksForEntry(entry).some(t=>f.basis!=='declared'||t.basis==='declared'))unknown=true;
   else return 'no';
   continue;
  }
  const value=f.key==='format'?entry.format:f.key==='license'?entry.license:entry.facts?.[f.key];
  if(value==null||value===''||(f.key==='declared_tasks'&&!value.length)){unknown=true;continue;}
  if(f.key==='inputs'){if(!value.length){unknown=true;continue;}if(!value.some(t=>t.shape?.some((_,i)=>f.value.every((d,j)=>t.shape[i+j]===d)))){if(value.some(t=>!t.shape||t.shape.some((_,i)=>i+f.value.length<=t.shape.length&&f.value.every((d,j)=>{const v=t.shape[i+j];return v===d||!Number.isSafeInteger(v)||v<0;}))))unknown=true;else return 'no';}}
  else if(f.key==='bytes'){if(!({'<':value<f.value,'<=':value<=f.value,'>':value>f.value,'>=':value>=f.value}[f.op]))return 'no';}
  else if(Array.isArray(value)){if(!value.includes(f.value))return 'no';}
  else if(String(value).toLowerCase()!==f.value)return 'no';
 }
 return unknown?'unknown':'match';
}
