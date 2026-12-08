import {readFile} from 'node:fs/promises';
import {homedir} from 'node:os';
import path from 'node:path';

// Opt-in only. Credentials are never written to manifests, receipts, URLs or logs.
export async function readApprovedHubToken(env=process.env){
 const value=env.HF_TOKEN||env.HUGGING_FACE_HUB_TOKEN;
 if(value)return validate(value);
 const home=env.HF_HOME||path.join(env.XDG_CACHE_HOME||path.join(homedir(),'.cache'),'huggingface');
 try{return validate(await readFile(env.HF_TOKEN_PATH||path.join(home,'token'),'utf8'));}
 catch(error){if(error.code==='ENOENT')throw Error('Approved HF authentication is absent. Run hf auth login or configure HF_TOKEN in this environment.');throw error;}
}
function validate(value){const token=value.trim();if(!token||/[\r\n\s]/.test(token))throw Error('Invalid HF credential format');return token;}
export function approvedHubFetch(fetchImpl,token){
 return async(input,options={})=>{
  let url=new URL(typeof input==='string'||input instanceof URL?input:input.url);
  // This adapter is only for the pinned Hub artifact URLs used by this harness.
  if(url.origin!=='https://huggingface.co')return fetchImpl(input,options);
  const headers=new Headers(options.headers);headers.set('Authorization',`Bearer ${token}`);
  for(let redirects=0;redirects<=8;redirects++){
   if(url.protocol!=='https:'||url.username||url.password)throw Error('Untrusted Hub download redirect');
   const response=await fetchImpl(url,{...options,headers,redirect:'manual'});
   if(![301,302,303,307,308].includes(response.status))return response;
   const location=response.headers.get('location');await response.body?.cancel();
   if(!location)throw Error('Hub redirect has no location');
   const next=new URL(location,url);
   if(next.origin!==url.origin)headers.delete('Authorization');
   url=next;
  }
  throw Error('Too many Hub download redirects');
 };
}
export async function installApprovedHubFetch(){
 const token=await readApprovedHubToken();globalThis.fetch=approvedHubFetch(globalThis.fetch,token);
}
