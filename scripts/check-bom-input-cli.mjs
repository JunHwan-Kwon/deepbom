import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {audit} from '../sdk/index.mjs';
import {runBomInputProbes} from './bom-input-probes.mjs';
const directory=await mkdtemp(join(tmpdir(),'deepbom-bom-input-'));
const artifact='scripts/fixtures/artifact-metadata/observable.onnx';
try{
 for(const {standard,input}of runBomInputProbes().inputs){
  const output={'cyclonedx-1.7':'cyclonedx','spdx-2.3':'spdx','spdx-3.0.1':'spdx-3.0.1'}[standard];
  const argv=['bin/deepbom.mjs','audit',artifact,'--output-format',output];
  const template=spawnSync(process.execPath,[...argv,'--bom-input-template'],{encoding:'utf8'});assert.equal(template.status,0,template.stderr);
  assert.equal(JSON.parse(template.stdout).artifact_sha256,input.artifact_sha256);
  const file=join(directory,standard+'.json');await writeFile(file,JSON.stringify(input));
  const document=await audit(artifact,{output,bomInput:file});assert(JSON.stringify(document).includes('DECLARED_UNVERIFIED'));
  const bad=spawnSync(process.execPath,[...argv,'--bom-input',file,'--metadata-template','generic'],{encoding:'utf8'});assert.equal(bad.status,1);assert.match(bad.stderr,/cannot be combined/);
 }
 console.log('BOM input CLI: templates, actual Node SDK exports and conflicting-option rejection passed for all three standards.');
}finally{await rm(directory,{recursive:true,force:true});}
