import {mkdtemp,readFile,writeFile,mkdir} from 'node:fs/promises';
import {spawnSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const flag=process.argv.indexOf('--output');
if(flag>=0&&(!process.argv[flag+1]||process.argv[flag+1].startsWith('-')))throw Error('--output requires a new directory.');
const directory=flag>=0?resolve(process.argv[flag+1]):await mkdtemp(join(tmpdir(),'deepbom-parser-mutations-'));
if(flag>=0)await mkdir(directory); // Never overwrite an existing directory.
const seeds=['web/samples/model-changes/reference.onnx','web/samples/model-changes/reference.tflite','web/samples/model-changes/reference.safetensors','scripts/fixtures/artifact-metadata/observable.gguf','web/samples/MNISTClassifier.mlmodel'];
const cases=[];
for(const seed of seeds){
 const bytes=await readFile(seed),extension=seed.slice(seed.lastIndexOf('.'));
 for(const [kind,data]of [['empty',Buffer.alloc(0)],['truncated',bytes.subarray(0,Math.min(7,bytes.length))]]){
  const filename=join(directory,kind+extension);await writeFile(filename,data,{flag:'wx'});
  const result=spawnSync(process.execPath,['bin/deepbom.mjs','audit',filename,'--summary'],{encoding:'utf8',timeout:15000,maxBuffer:512*1024});
  assert(!result.error,`${seed}/${kind}: ${result.error}`);assert.equal(result.signal,null);assert.equal(result.status,1,`${seed}/${kind}: malformed input accepted`);
  assert(result.stderr.trim(),'missing input error');assert(!/panicked at|stack overflow|RuntimeError: unreachable/.test(result.stderr));
  cases.push({seed,mutation:kind,file:filename.slice(directory.length+1),sha256:createHash('sha256').update(data).digest('hex'),exit_code:result.status});
 }
}
await writeFile(join(directory,'results.json'),JSON.stringify({schema:'deepbom.parser_mutation_probe.v1',cases,boundary:'Ten bounded empty/truncated-input rejection cases; no coverage-guided fuzzing or unknown-vulnerability claim.'},null,2)+'\n',{flag:'wx'});
console.log(`Parser mutation probe: ${cases.length} isolated rejection cases passed. Corpus: ${directory}`);
