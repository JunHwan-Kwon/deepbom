import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
process.chdir(fileURLToPath(new URL('.',import.meta.url)));
const expected=JSON.parse(readFileSync('expected.json')),records=[];
mkdirSync('results',{recursive:true});
for(const [file,hash]of Object.entries(expected.fixtures))if(createHash('sha256').update(readFileSync(file)).digest('hex')!==hash)throw Error('Fixture hash mismatch: '+file);
const executable=process.env.DEEPBOM_CLI?process.execPath:'deepbom',prefix=process.env.DEEPBOM_CLI?[path.resolve(process.env.DEEPBOM_CLI)]:[];
for(const test of expected.cases){
 const r=spawnSync(executable,[...prefix,...test.args],{encoding:'utf8',timeout:120000,maxBuffer:64*1024*1024});let doc;try{doc=JSON.parse(r.stdout);}catch{if(test.error_contains)doc={error:r.stderr};else throw Error('No valid result: '+test.id+' '+(r.error?.message||r.stderr));}
 writeFileSync('results/'+test.id+'.json',JSON.stringify(doc,null,2)+'\n');
 const pass=r.status===test.exit&&(!test.status||doc.status===test.status)&&(!test.decision||doc.change_policy?.decision===test.decision)&&(!test.error_contains||((r.stderr||'')+JSON.stringify(doc)).includes(test.error_contains))&&(!test.reason||doc.tensors?.some(t=>t.reason===test.reason))&&(!test.values||doc.coverage?.compared_values===test.values);
 records.push({id:test.id,pass,exit:r.status,status:doc.status??null,decision:doc.change_policy?.decision??null,failure_mode:test.failure_mode??null,version:doc.version||null,receipt_sha256:doc.receipt_sha256||null});
}
writeFileSync('results/record.json',JSON.stringify({generated_at:new Date().toISOString(),runtime:process.version,records},null,2)+'\n');
console.log(records);if(records.some(r=>!r.pass))process.exitCode=1;
