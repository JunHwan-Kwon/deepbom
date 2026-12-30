import {readFile,writeFile,stat} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import {discoverHuggingFace,hfSafePath} from '../../web/lib/huggingface-input.js';
import {canonicalJson} from '../../web/lib/report-utils.js';
import {sha256TextHex} from '../../web/lib/sha256-sync.js';

export async function observeUpstream(locator,{previous=null,fetchImpl=fetch,observedAt=new Date().toISOString()}={}){
  const current=await discoverHuggingFace(locator,{fetchImpl});
  if(current.gated||current.private)throw Error('Upstream inventory supports public ungated repositories only.');
  if(previous){
    const {snapshot_sha256,...body}=previous;
    if(body.schema!=='deepbom.upstream_snapshot.v1'||sha256TextHex(canonicalJson(body))!==snapshot_sha256||body.repository!==current.repository||body.requested_revision!==current.requested_revision||!Array.isArray(body.files))throw Error('Previous snapshot must bind the same repository and watched revision with a valid content digest.');
    if(body.files.length>20000||!/^[a-f0-9]{40}$/.test(body.revision||''))throw Error('Invalid previous snapshot inventory.');
    const paths=new Set();for(const file of body.files){if(!file||hfSafePath(file.path)!==file.path||paths.has(file.path)||(file.sha256!==null&&!/^[a-f0-9]{64}$/.test(file.sha256||''))||(file.size!==null&&(!Number.isSafeInteger(file.size)||file.size<0)))throw Error('Invalid previous snapshot file.');paths.add(file.path);}
  }
  const old=new Map((previous?.files??[]).map(f=>[f.path,f])),now=new Map(current.models.map(f=>[f.path,f]));
  const changes=[];
  if(previous){
    if(previous.revision!==current.revision)changes.push({kind:'revision_changed',before:previous.revision,after:current.revision});
    if(previous.license!==current.license)changes.push({kind:'license_declaration_changed',before:previous.license,after:current.license});
    for(const [path,file]of now){const prior=old.get(path);if(!prior)changes.push({kind:'model_file_added',path});else if(prior.sha256!==file.sha256||prior.size!==file.size)changes.push({kind:'file_metadata_changed',path,before:prior,after:file});}
    for(const path of old.keys())if(!now.has(path))changes.push({kind:'model_file_no_longer_listed',path});
  }
  const body={schema:'deepbom.upstream_snapshot.v1',repository:current.repository,requested_revision:current.requested_revision,revision:current.revision,observed_at:new Date(observedAt).toISOString(),license:current.license,files:current.models,previous_snapshot_sha256:previous?.snapshot_sha256??null,changes,boundary:'Public HF metadata observation; LFS digests and license are publisher declarations, not locally hashed model bytes. Metadata changes do not establish a vulnerability, backdoor, license conclusion or performance change. An HTTP error is unavailable evidence, not proof of deletion or a private transition.'};
  return {...body,snapshot_sha256:sha256TextHex(canonicalJson(body))};
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const args=process.argv.slice(2),locator=args.shift(),options={};
  for(let i=0;i<args.length;i+=2){if(!['--previous','--output'].includes(args[i])||!args[i+1]||args[i+1].startsWith('--')||options[args[i]])throw Error('Use HF_LOCATOR [--previous snapshot.json] --output new-snapshot.json.');options[args[i]]=args[i+1];}
  if(!locator||!options['--output'])throw Error('Use HF_LOCATOR [--previous snapshot.json] --output new-snapshot.json.');
  if(options['--previous']&&(await stat(options['--previous'])).size>4*1024*1024)throw Error('Previous snapshot exceeds 4 MiB.');
  const previous=options['--previous']?JSON.parse(await readFile(options['--previous'],'utf8')):null;
  const result=await observeUpstream(locator,{previous});
  await writeFile(options['--output'],JSON.stringify(result,null,2)+'\n',{flag:'wx'});
  console.log(`${result.changes.length} metadata change(s); new snapshot saved. No model bytes downloaded.`);
}
