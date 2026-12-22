import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync,lstatSync,mkdirSync,readdirSync,readFileSync,renameSync,rmSync,writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {gzipSync,gunzipSync} from 'node:zlib';
const prefix='reference/cyclonedx/1.7/examples/';
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
const readJson=file=>JSON.parse(readFileSync(file,'utf8'));
const atomic=(file,value)=>{const tmp=file+'.tmp';writeFileSync(tmp,JSON.stringify(value,null,2)+'\n');renameSync(tmp,file);};

export function retainReferenceExamples(root=path.resolve(fileURLToPath(new URL('..',import.meta.url)))) {
  const directory=path.join(root,prefix), current=readJson(path.join(directory,'current-reference.json'));
  const keep=new Set([current.directory,readJson(path.join(directory,'historical-reference.json')).directory]);
  // Public model evidence is deliberately pinned independently of the regression.
  const inspection=path.join(root,'config/model-page-inspections.v1.json');
  if(existsSync(inspection)) for(const name of readFileSync(inspection,'utf8').match(/mobilenet-v2-quant-[a-f0-9]{64}/g)||[]) keep.add(name);
  for(const name of keep) assert(existsSync(path.join(directory,name)),`Missing retained reference ${name}`);
  const retiredFile=path.join(directory,'archived-sets.json');
  const archive=existsSync(retiredFile)?readJson(retiredFile):{schema:'deepbom.reference_archive_index.v1',sets:[]};
  let commit=null, tracked=new Map();
  try {
    commit=execFileSync('git',['rev-parse','HEAD'],{cwd:root,encoding:'utf8',stdio:['ignore','pipe','ignore']}).trim();
    const lines=execFileSync('git',['ls-tree','-r',commit,'--',prefix],{cwd:root,encoding:'utf8'}).trim().split('\n');
    tracked=new Map(lines.filter(Boolean).map(line=>{const [metadata,file]=line.split('\t');return [file,metadata.split(' ')[2]];}));
  } catch { /* Source archives have no Git history; preserve a local recovery bundle. */ }
  const removals=[];
  for(const entry of readdirSync(directory,{withFileTypes:true})) {
    if(!/^mobilenet-v2-quant-[a-f0-9]{64}$/.test(entry.name)||keep.has(entry.name))continue;
    assert(entry.isDirectory()&&!entry.isSymbolicLink(),'Reference set must be a regular directory');
    const dir=path.join(directory,entry.name), manifest=readJson(path.join(dir,'producer.json'));
    assert.equal(manifest.directory,entry.name);
    const names=[...Object.keys(manifest.files),'producer.json'].sort();
    assert.deepEqual(readdirSync(dir).sort(),names,'Unexpected files must be reviewed before retiring a set');
    const files={};let inGit=Boolean(commit);
    for(const name of names) {
      assert.equal(path.basename(name),name);const file=path.join(dir,name);assert(lstatSync(file).isFile());
      const bytes=readFileSync(file);files[name]=digest(bytes);
      if(name!=='producer.json')assert.equal(files[name],manifest.files[name],`Changed reference ${entry.name}/${name}`);
      if(inGit) inGit=tracked.get(prefix+entry.name+'/'+name)===execFileSync('git',['hash-object','--',file],{cwd:root,encoding:'utf8'}).trim();
    }
    let recovery;
    if(inGit) recovery={kind:'git',commit,path:prefix+entry.name};
    else {
      const backupDir=path.join(root,'.local-validation/reference-archives');mkdirSync(backupDir,{recursive:true});
      const backup={directory:entry.name,files:Object.fromEntries(names.map(name=>[name,readFileSync(path.join(dir,name)).toString('base64')]))};
      const bytes=gzipSync(JSON.stringify(backup)), filename=entry.name+'.json.gz';
      const saved=path.join(backupDir,filename);writeFileSync(saved,bytes);
      const restored=JSON.parse(gunzipSync(readFileSync(saved)));
      for(const name of names)assert.equal(digest(Buffer.from(restored.files[name],'base64')),files[name]);
      recovery={kind:'local_recovery_bundle',file:filename,sha256:digest(bytes),published:false};
    }
    const row={directory:entry.name,files,recovery};
    const previous=archive.sets.findIndex(r=>r.directory===entry.name);
    if(previous<0)archive.sets.push(row);else archive.sets[previous]=row;
    removals.push(dir);
  }
  archive.sets.sort((a,b)=>a.directory.localeCompare(b.directory));
  atomic(retiredFile,archive); // Recovery record is durable before removing payloads.
  for(const dir of removals)rmSync(dir,{recursive:true});
  const allowlist=path.join(root,'config/public-source-files.v1.txt');
  if(existsSync(allowlist)) {
    const lines=readFileSync(allowlist,'utf8').trim().split('\n').filter(line=>!line.startsWith(prefix)||existsSync(path.join(root,line)));
    for(const name of readdirSync(directory)) {
      const full=path.join(directory,name);
      if(lstatSync(full).isFile())lines.push(prefix+name);
      else if(keep.has(name))for(const file of readdirSync(full))lines.push(prefix+name+'/'+file);
    }
    writeFileSync(allowlist,[...new Set(lines)].sort().join('\n')+'\n');
  }
  return {retained:[...keep].sort(),retired:removals.length,archived:archive.sets.length};
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))console.log(JSON.stringify(retainReferenceExamples()));
