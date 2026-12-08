import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, readFile, writeFile, stat, rename, rm, open } from 'node:fs/promises';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import path from 'node:path';
import { hfFileUrl, hfSafePath, readBoundedResponse } from '../web/lib/huggingface-input.js';

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
export async function mapLimit(rows, limit, fn) {
  const results = new Array(rows.length); let next = 0;
  await Promise.all(Array.from({length:Math.min(limit,rows.length)},async()=>{
    while(next<rows.length){const i=next++; results[i]=await fn(rows[i],i);}
  })); return results;
}
export function fileRecord(row) {
  const name=hfSafePath(row.rfilename);
  if(!Number.isSafeInteger(row.size)||row.size<0)throw Error(`Missing exact size: ${name}`);
  const expected=row.lfs?.sha256??null;
  if(expected&&!/^[a-f0-9]{64}$/.test(expected))throw Error(`Invalid upstream digest: ${name}`);
  return {path:name,size_bytes:row.size,upstream_sha256:expected,git_blob_sha1:row.blobId??null};
}
async function request(url, options={}) {
  const { timeoutMs = 90000, ...fetchOptions } = options;
  let last;
  for(let attempt=0;attempt<4;attempt++){
    try {
      const response=await fetch(url,{...fetchOptions,signal:AbortSignal.timeout(timeoutMs),headers:{'User-Agent':'DEEPBOM-model-evidence/2.6.3',...options.headers}});
      if([429,500,502,503,504].includes(response.status)){
        const wait=Math.min(60,Math.max(2**attempt,Number(response.headers.get('retry-after'))||0));
        await response.body?.cancel(); if(attempt===3)throw Error(`HTTP ${response.status}`);
        await new Promise(resolve=>setTimeout(resolve,wait*1000)); continue;
      }
      if(response.status===401||response.status===403){
        await response.body?.cancel();
        const error=new Error(`Hugging Face access restricted: HTTP ${response.status}`);
        error.code='HF_ACCESS_RESTRICTED';
        throw error;
      }
      return response;
    }catch(error){last=error;if(error.code==='HF_ACCESS_RESTRICTED'||attempt===3)throw error;await new Promise(resolve=>setTimeout(resolve,1000*(attempt+1)));}
  } throw last;
}
export function sourceFile(model, descriptor, cacheDir, {fullPath=null}={}) {
  const url=hfFileUrl(model.repository,model.revision,descriptor.path);
  const key=sha256(Buffer.from(url)); const reads=new Map();
  return {name:descriptor.path.split('/').pop(),size:descriptor.size_bytes,reads,
    slice(start=0,end=descriptor.size_bytes){
      if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start<0||end<start||end>descriptor.size_bytes)throw Error('Invalid range');
      if(end-start>64*1024**2)throw Error('Range exceeds 64 MiB inspection limit');
      return {arrayBuffer:async()=>{
        const rangeKey=`${start}-${end}`;
        let bytes;
        if(fullPath){
          const handle=await open(fullPath,'r');try{bytes=Buffer.alloc(end-start);let cursor=0;while(cursor<bytes.length){const result=await handle.read(bytes,cursor,bytes.length-cursor,start+cursor);if(!result.bytesRead)throw Error('Truncated local source');cursor+=result.bytesRead;}}finally{await handle.close();}
        } else {
          const cache=path.join(cacheDir,'ranges',key+'-'+rangeKey); await mkdir(path.dirname(cache),{recursive:true});
          try{bytes=await readFile(cache);const receipt=JSON.parse(await readFile(cache+'.json','utf8'));if(bytes.length!==end-start||sha256(bytes)!==receipt.sha256)throw Error('Range cache integrity mismatch');}
          catch(error){
            if(error.code!=='ENOENT')throw error;
            const response=await request(url+`?download=true&deepbom_range=${rangeKey}`,{headers:{Range:`bytes=${start}-${end-1}`,'Accept-Encoding':'identity'}});
            const contentRange=`bytes ${start}-${end-1}/${descriptor.size_bytes}`;
            if(response.status!==206||response.headers.get('content-range')!==contentRange){await response.body?.cancel();throw Error(`Range not confirmed for ${descriptor.path}: HTTP ${response.status}; expected ${contentRange}`);}
            bytes=Buffer.from(await readBoundedResponse(response,end-start));if(bytes.length!==end-start)throw Error('Truncated remote range');
            await writeFile(cache,bytes);await writeFile(cache+'.json',JSON.stringify({sha256:sha256(bytes),url,start,end,size_bytes:descriptor.size_bytes}));
          }
        }
        reads.set(rangeKey,{start,end_exclusive:end,sha256:sha256(bytes)});
        return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
      }};
    },
  };
}
export async function smallFile(model, descriptor, cacheDir) {
  const limit=descriptor.path.endsWith('.safetensors.index.json')?64*1024**2:16*1024**2;
  if(descriptor.size_bytes>limit)throw Error('Metadata file exceeds bounded inspection limit');
  const url=hfFileUrl(model.repository,model.revision,descriptor.path),target=path.join(cacheDir,'metadata',sha256(Buffer.from(url)));
  await mkdir(path.dirname(target),{recursive:true});let bytes;
  try{bytes=await readFile(target);}catch(error){if(error.code!=='ENOENT')throw error;const response=await request(url+'?download=true');bytes=Buffer.from(await readBoundedResponse(response,limit));await writeFile(target,bytes);}
  if(bytes.length!==descriptor.size_bytes)throw Error('Metadata size mismatch: '+descriptor.path);
  const digest=sha256(bytes);
  if(descriptor.upstream_sha256&&digest!==descriptor.upstream_sha256)throw Error('Metadata SHA-256 mismatch');
  if(!descriptor.upstream_sha256&&descriptor.git_blob_sha1){const git=createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');if(git!==descriptor.git_blob_sha1)throw Error('Metadata Git blob digest mismatch');}
  return {bytes,identity:{...descriptor,verified_sha256:digest,verification:'entire_file'}};
}
export async function wholeFile(model, descriptor, cacheDir) {
  if(!descriptor.upstream_sha256)throw Error('Full model verification requires an independent upstream SHA-256');
  const target=path.join(cacheDir,'full',descriptor.upstream_sha256);await mkdir(path.dirname(target),{recursive:true});
  async function verify(){try{if((await stat(target)).size!==descriptor.size_bytes)return false;const hash=createHash('sha256');for await(const chunk of createReadStream(target))hash.update(chunk);return hash.digest('hex')===descriptor.upstream_sha256;}catch(error){if(error.code==='ENOENT')return false;throw error;}}
  if(!await verify()){
    const response=await request(hfFileUrl(model.repository,model.revision,descriptor.path)+'?download=true',{timeoutMs:1200000});
    if(!response.ok||!response.body)throw Error('Full download HTTP '+response.status);
    const partial=target+'.partial';let count=0;const hash=createHash('sha256');
    async function* bound(){for await(const chunk of Readable.fromWeb(response.body)){count+=chunk.length;if(count>descriptor.size_bytes)throw Error('Download exceeds pinned size');hash.update(chunk);yield chunk;}}
    try{await pipeline(bound(),createWriteStream(partial));if(count!==descriptor.size_bytes||hash.digest('hex')!==descriptor.upstream_sha256)throw Error('Full file identity mismatch');await rename(partial,target);}catch(error){await rm(partial,{force:true});throw error;}
  }
  return target;
}
