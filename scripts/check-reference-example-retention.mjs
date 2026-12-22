import assert from 'node:assert/strict';
import {mkdtempSync,mkdirSync,readFileSync,writeFileSync,existsSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {gunzipSync} from 'node:zlib';
import {retainReferenceExamples} from './reference-example-retention.mjs';
const root=mkdtempSync(path.join(tmpdir(),'deepbom-reference-retention-'));
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const prefix='reference/cyclonedx/1.7/examples/';
try {
 const dir=path.join(root,prefix);mkdirSync(dir,{recursive:true});mkdirSync(path.join(root,'config'));
 const names=['a','b','c'].map(c=>'mobilenet-v2-quant-'+c.repeat(64));
 for(const name of names){mkdirSync(path.join(dir,name));writeFileSync(path.join(dir,name,'data.json'),'{}');writeFileSync(path.join(dir,name,'producer.json'),JSON.stringify({directory:name,files:{'data.json':hash('{}')}}));}
 mkdirSync(path.join(dir,'mobilenet-v2-quant'));
 writeFileSync(path.join(dir,'current-reference.json'),JSON.stringify({directory:names[0]}));
 writeFileSync(path.join(dir,'historical-reference.json'),JSON.stringify({directory:'mobilenet-v2-quant'}));
 writeFileSync(path.join(root,'config/model-page-inspections.v1.json'),JSON.stringify({path:prefix+names[1]+'/data.json'}));
 writeFileSync(path.join(root,'config/public-source-files.v1.txt'),names.map(n=>prefix+n+'/data.json').join('\n')+'\n');
 const result=retainReferenceExamples(root);assert.equal(result.retired,1);assert(existsSync(path.join(dir,names[0])));assert(existsSync(path.join(dir,names[1])));assert(!existsSync(path.join(dir,names[2])));
 const retired=JSON.parse(readFileSync(path.join(dir,'archived-sets.json'))).sets[0];assert.equal(retired.recovery.published,false);
 const bytes=readFileSync(path.join(root,'.local-validation/reference-archives',retired.recovery.file));assert.equal(hash(bytes),retired.recovery.sha256);
 const restored=JSON.parse(gunzipSync(bytes));assert.equal(Buffer.from(restored.files['data.json'],'base64').toString(),'{}');
 assert(!readFileSync(path.join(root,'config/public-source-files.v1.txt'),'utf8').includes(names[2]));
 assert.equal(retainReferenceExamples(root).retired,0);
 // A modified payload is never silently discarded.
 const bad='mobilenet-v2-quant-'+'d'.repeat(64);mkdirSync(path.join(dir,bad));writeFileSync(path.join(dir,bad,'data.json'),'changed');writeFileSync(path.join(dir,bad,'producer.json'),JSON.stringify({directory:bad,files:{'data.json':hash('{}')}}));
 assert.throws(()=>retainReferenceExamples(root),/Changed reference/);assert(existsSync(path.join(dir,bad,'data.json')));
 console.log('Reference retention: active/pinned/history preserved, recoverable archive, allowlist closure, idempotence, corrupt payload protection passed.');
}finally{rmSync(root,{recursive:true,force:true});}
