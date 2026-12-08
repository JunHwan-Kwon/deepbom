// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Jun-Hwan Kwon
import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {readFile,realpath,stat,writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const SCHEMA='deepbom.release_file_manifest.v1';
function checkName(name){
  if(typeof name!=='string'||!name||name.includes('\\')||name.includes(':')||name.startsWith('/')||name.split('/').some(p=>!p||p==='.'||p==='..'))throw Error('Expected a relative POSIX file path: '+name);
}
async function file(root,name){
  checkName(name);const resolved=await realpath(path.resolve(root,name));
  const relative=path.relative(root,resolved);
  if(relative==='..'||relative.startsWith('..'+path.sep)||path.isAbsolute(relative))throw Error('File escapes root: '+name);
  if(!(await stat(resolved)).isFile())throw Error('Not a regular file: '+name);
  const hash=createHash('sha256');let size=0;
  for await(const bytes of createReadStream(resolved)){hash.update(bytes);size+=bytes.length;}
  return {path:name,size,sha256:hash.digest('hex')};
}
export async function createManifest(root,names){
  if(!Array.isArray(names)||!names.length||names.length>4096||new Set(names).size!==names.length)throw Error('Supply 1–4096 distinct files');
  root=await realpath(root);const files=[];
  for(const name of [...names].sort())files.push(await file(root,name));
  return {schema:SCHEMA,algorithm:'SHA-256',scope:'explicit-file-list',files};
}
export async function verifyManifest(root,manifest){
  if(manifest?.schema!==SCHEMA||manifest.algorithm!=='SHA-256'||manifest.scope!=='explicit-file-list'||!Array.isArray(manifest.files)||!manifest.files.length||manifest.files.length>4096)throw Error('Unsupported manifest');
  const seen=new Set(),results=[];root=await realpath(root);
  for(const expected of manifest.files){
    checkName(expected?.path);
    if(seen.has(expected.path)||!Number.isSafeInteger(expected.size)||expected.size<0||!/^[a-f0-9]{64}$/.test(expected.sha256))throw Error('Invalid or duplicate manifest entry');
    seen.add(expected.path);
    try{const actual=await file(root,expected.path);results.push({path:expected.path,status:actual.sha256===expected.sha256&&actual.size===expected.size?'match':'mismatch',expected,actual});}
    catch(error){results.push({path:expected.path,status:'unavailable',reason:error.message});}
  }
  return {schema:'deepbom.release_file_manifest_check.v1',status:results.every(r=>r.status==='match')?'pass':'fail',signature_verified:false,scope:'explicit-file-list',files:results};
}
async function main(){
  const [operation,...args]=process.argv.slice(2),names=[],options={};
  if(!['create','verify'].includes(operation))throw Error('Use create --root DIR --out FILE files... or verify --root DIR --manifest FILE');
  for(let i=0;i<args.length;i++){
    if(['--root','--out','--manifest'].includes(args[i])){const key=args[i];if(options[key]||!args[i+1]||args[i+1].startsWith('--'))throw Error('Invalid option '+key);options[key]=args[++i];}
    else if(args[i].startsWith('--'))throw Error('Unknown option '+args[i]);else names.push(args[i]);
  }
  const root=await realpath(options['--root']||'.');
  if(operation==='create'){
    if(!options['--out']||options['--manifest'])throw Error('create requires --out and no --manifest');
    const destination=path.resolve(options['--out']);
    const manifest=await createManifest(root,names);
    for(const name of names)if(await realpath(path.resolve(root,name))===destination)throw Error('Manifest cannot include itself');
    await writeFile(destination,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify({status:'created',files:manifest.files.length,manifest:destination,signature_created:false}));
  }else{
    if(!options['--manifest']||options['--out']||names.length)throw Error('verify requires --manifest and no extra files');
    const source=await readFile(options['--manifest']);if(source.length>2*1024*1024)throw Error('Manifest exceeds 2 MiB');
    const result=await verifyManifest(root,JSON.parse(source));console.log(JSON.stringify(result,null,2));if(result.status!=='pass')process.exitCode=1;
  }
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))main().catch(error=>{console.error(error.message);process.exitCode=1;});
