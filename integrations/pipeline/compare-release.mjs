#!/usr/bin/env node
import {spawnSync} from 'node:child_process';
import {mkdir,readFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const cli=fileURLToPath(new URL('../../bin/deepbom.mjs',import.meta.url));
const options={};
for(let i=2;i<process.argv.length;i+=2){const key=process.argv[i];if(!['--reference','--candidate','--policy','--output-dir','--method'].includes(key)||!process.argv[i+1]||Object.hasOwn(options,key))throw Error('Use --reference FILE --candidate FILE --policy FILE --output-dir DIRECTORY [--method PROCEDURE].');options[key]=process.argv[i+1];}
for(const required of ['--reference','--candidate','--policy','--output-dir'])if(!options[required])throw Error('Missing '+required);
const output=path.resolve(options['--output-dir']);await mkdir(output,{recursive:true});
const diffPath=path.join(output,'comparison.json'),bundlePath=path.join(output,'review.zip');
const args=['diff',path.resolve(options['--reference']),path.resolve(options['--candidate']),'--change-policy',path.resolve(options['--policy']),'--json','--no-clobber','--output',diffPath];
if(options['--method'])args.push('--lineage-method',options['--method']);
const result=spawnSync(process.execPath,[cli,...args],{encoding:'utf8',timeout:300000,maxBuffer:32*1024*1024});
if(![0,2,3].includes(result.status))throw Error('Comparison failed without a policy record: '+(result.error?.message||result.stderr));
const document=JSON.parse(await readFile(diffPath,'utf8'));
const policy=document.change_policy;
if(!policy||!['pass','block','pending'].includes(policy.decision))throw Error('Comparison did not emit a change-scope decision.');
const review=spawnSync(process.execPath,[cli,'review',diffPath,'--format','bundle','--no-clobber','--output',bundlePath],{encoding:'utf8',timeout:120000,maxBuffer:4*1024*1024});
if(review.status!==0)throw Error('Review export failed: '+(review.error?.message||review.stderr));
process.stdout.write(JSON.stringify({schema:'deepbom.release_comparison_output.v1',reference_sha256:document.baseline.sha256,candidate_sha256:document.candidate.sha256,policy_result_sha256:policy.result_sha256,decision:policy.decision,status:policy.status,comparison_path:diffPath,review_path:bundlePath,boundary:'Technical scope evidence only; no publication, registry mutation, clinical or legal release authorization.'})+'\n');
process.exitCode=result.status;
