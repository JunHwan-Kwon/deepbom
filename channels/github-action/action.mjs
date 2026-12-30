import {existsSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {mkdtemp,readFile,appendFile} from 'node:fs/promises';
import path from 'node:path';
const version='2.10.0',e=process.env,dir=await mkdtemp(path.join(e.RUNNER_TEMP||'/tmp','deepbom-evidence-'));
if(!e.DEEPBOM_CANDIDATE)throw Error('artifact is required');
if(e.DEEPBOM_REFERENCE&&!e.DEEPBOM_POLICY)throw Error('An explicit change-policy is required for comparison.');
const output=path.join(dir,e.DEEPBOM_REFERENCE?'comparison.json':'artifact.json');
await appendFile(e.GITHUB_OUTPUT,`evidence_path=${dir}\n`);
const args=e.DEEPBOM_REFERENCE?['diff',path.resolve(e.DEEPBOM_REFERENCE),path.resolve(e.DEEPBOM_CANDIDATE),'--change-policy',path.resolve(e.DEEPBOM_POLICY),'--json']:['audit',path.resolve(e.DEEPBOM_CANDIDATE),'--format','envelope'];
// Invoke npm through Node on every runner, including Windows where npx is a .cmd wrapper.
const nodeDirectory=path.dirname(process.execPath),npmCli=[path.resolve(nodeDirectory,'../lib/node_modules/npm/bin/npm-cli.js'),path.resolve(nodeDirectory,'node_modules/npm/bin/npm-cli.js')].find(existsSync);
if(!npmCli)throw Error('The setup-node npm CLI was not found.');
const result=spawnSync(process.execPath,[npmCli,'exec','--yes','--package','deepbom@'+version,'--','deepbom',...args,'--output',output,'--no-clobber'],{encoding:'utf8',timeout:300000,maxBuffer:4*1024*1024});
if(![0,2,3].includes(result.status))throw Error('Inspection failed: '+(result.error?.message||result.stderr));
const record=JSON.parse(await readFile(output,'utf8')),decision=record.change_policy?.decision||'not_assessed';
if(!['pass','block','pending','not_assessed'].includes(decision))throw Error('Unexpected scope decision.');
await appendFile(e.GITHUB_OUTPUT,`decision=${decision}\n`);
const hashes=[record.baseline?.sha256,record.candidate?.sha256,record.identity?.sha256].filter(h=>/^[a-f0-9]{64}$/.test(h));
const summary=`<!-- deepbom-model-change -->\n### DEEPBOM model change evidence\n\nTechnical scope: **${decision}**\n\n${hashes.map(h=>'SHA-256: `'+h+'`').join('\n\n')}\n\nAnalyzer ${version}. See the workflow evidence artifact for full coverage and limits. This is not release approval, model quality, or publisher authentication.\n`;
if(e.GITHUB_STEP_SUMMARY)await appendFile(e.GITHUB_STEP_SUMMARY,summary);
if(e.DEEPBOM_COMMENT==='true'){
 const event=JSON.parse(await readFile(e.GITHUB_EVENT_PATH,'utf8')),pr=event.pull_request;
 if(e.GITHUB_EVENT_NAME!=='pull_request'||pr?.head?.repo?.full_name!==e.GITHUB_REPOSITORY||!Number.isSafeInteger(pr?.number))throw Error('PR comments are allowed only for same-repository pull_request events.');
 if(!e.DEEPBOM_COMMENT_TOKEN)throw Error('An explicit comment token is required.');
 const response=await fetch(`https://api.github.com/repos/${e.GITHUB_REPOSITORY}/issues/${pr.number}/comments`,{method:'POST',headers:{Authorization:'Bearer '+e.DEEPBOM_COMMENT_TOKEN,'Content-Type':'application/json','X-GitHub-Api-Version':'2022-11-28'},body:JSON.stringify({body:summary}),signal:AbortSignal.timeout(15000)});
 if(!response.ok)throw Error('GitHub declined the optional PR comment. Evidence is retained.');
}
process.exitCode=decision==='block'?2:decision==='pending'?3:result.status;
