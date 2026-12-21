// Run three installed tools against one isolated local artifact directory.
// No model execution; tool versions and raw output hashes are retained.
import {spawnSync} from 'node:child_process';
import {mkdtempSync,mkdirSync,copyFileSync,readFileSync,writeFileSync} from 'node:fs';
import {resolve,join,basename} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
const [model,out]=process.argv.slice(2);
if(!model||!out)throw Error('Usage: node scripts/compare-model-tools.mjs MODEL.onnx OUTPUT_DIRECTORY (installed cdxgen, airom and deepbom required)');
const destination=resolve(out);mkdirSync(destination,{recursive:true});
const input=mkdtempSync(join(tmpdir(),'deepbom-tool-input-'));copyFileSync(model,join(input,basename(model)));
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
const runs=[
 {name:'cdxgen',command:process.env.DEEPBOM_CDXGEN||'cdxgen',versionArgs:['--version'],args:['-t','ai','--include-formulation','--no-install-deps','-o',join(destination,'cdxgen.json'),input]},
 {name:'airom',command:process.env.DEEPBOM_AIROM||'airom',versionArgs:['version'],args:['scan',input,'--offline','--stats','-o','json='+join(destination,'airom.json'),'-o','cyclonedx='+join(destination,'airom-cdx.json')]},
 {name:'deepbom',command:process.env.DEEPBOM_AUDIT_BIN||'deepbom',versionArgs:['--version'],args:['audit',join(input,basename(model)),'--output-format','cyclonedx']}
];
const records=[];
for(const run of runs){
 const version=spawnSync(run.command,run.versionArgs,{encoding:'utf8'});if(version.error||version.status!==0)throw Error(`${run.name} unavailable: ${version.error||version.stderr}`);
 const start=performance.now();const result=spawnSync(run.command,run.args,{encoding:'utf8',maxBuffer:64*1024*1024,timeout:180000,env:{...process.env,FETCH_LICENSE:'false'}});
 if(result.error)throw result.error;
 writeFileSync(join(destination,run.name+'.log'),result.stderr||'');
 if(run.name==='deepbom')writeFileSync(join(destination,'deepbom.json'),result.stdout);
 const file=join(destination,run.name+'.json'),output=readFileSync(file);JSON.parse(output);
 records.push({tool:run.name,version:version.stdout.trim(),exit_code:result.status,elapsed_ms:Math.round(performance.now()-start),arguments:run.args.map(a=>a.replaceAll(input,'INPUT').replaceAll(destination,'OUTPUT')),output_sha256:digest(output)});
}
writeFileSync(join(destination,'run.json'),JSON.stringify({schema:'deepbom.tool_comparison_run.v1',artifact:{filename:basename(model),bytes:readFileSync(model).length,sha256:digest(readFileSync(model))},runs:records},null,2)+'\n');
console.log(JSON.stringify(records.map(r=>({tool:r.tool,exit:r.exit_code,ms:r.elapsed_ms}))));
