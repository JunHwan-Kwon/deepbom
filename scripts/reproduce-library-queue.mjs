// Bounded, read-only reproduction. A maintainer reviews the run before promotion.
import {mkdir,writeFile,readFile} from 'node:fs/promises';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {libraryEvidence,librarySource} from '../web/lib/library-contract.js';
import {hfFileUrl,readBoundedResponse} from '../web/lib/huggingface-input.js';
const directory=path.resolve(process.argv[2]||'.local-validation/library-reproduction');await mkdir(directory,{recursive:true});
const response=await fetch('https://deepbom.org/api/library/?status=submitted',{signal:AbortSignal.timeout(15000)});if(!response.ok)throw Error('Queue unavailable.');const queue=await response.json(),results=[];
const eligible=queue.records.filter(row=>Number.isSafeInteger(row.source?.size)&&row.source.size<=64*1024*1024);
// Rotate the bounded visible queue so an unreproducible first item does not starve later requests.
const offset=eligible.length?(Math.floor(Date.now()/86400000)*3)%eligible.length:0;
const selected=[...eligible.slice(offset),...eligible.slice(0,offset)].slice(0,3);
for(const row of selected){
 const source=librarySource(row.source);if(source.size>64*1024*1024){results.push({id:row.id,status:'not_assessed_size_limit'});continue;}
 try{const r=await fetch(hfFileUrl(source.repository,source.revision,source.path),{signal:AbortSignal.timeout(120000),credentials:'omit'}),bytes=await readBoundedResponse(r,64*1024*1024);if(bytes.length!==source.size||createHash('sha256').update(bytes).digest('hex')!==source.sha256)throw Error('Public-file identity mismatch');
 const filename=path.join(directory,row.id+'.'+source.path.split('.').at(-1)),out=path.join(directory,row.id+'.envelope.json');await writeFile(filename,bytes,{flag:'wx'});
 const run=spawnSync(process.execPath,[process.env.DEEPBOM_REPRODUCTION_ENTRY||'bin/deepbom.mjs','audit',filename,'--format','envelope','--output',out,'--no-clobber'],{timeout:180000,maxBuffer:4*1024*1024,encoding:'utf8'});if(run.status!==0)throw Error('Audit did not complete; package companions or format support may be required.');
 const envelope=JSON.parse(await readFile(out,'utf8')),summary=libraryEvidence(envelope),p=envelope.provenance;
 const producerMatches=p.analyzer_semantic_version===row.submission.analyzer.version&&p.analyzer_bundle_content_sha256===row.submission.analyzer.bundle_sha256;
 results.push({id:row.id,status:producerMatches&&summary.inventory_sha256===row.submission.evidence.inventory_sha256?'inventory_reproduced':'not_reproduced',producer_matches:producerMatches,inventory_sha256:summary.inventory_sha256,source_envelope_sha256:summary.source_envelope_sha256,boundary:'Reproduces the published inventory projection only. No model quality, weights or historical ancestry verdict.'});
 }catch(e){results.push({id:row.id,status:'not_assessed',reason:e.message});}
}
await writeFile(path.join(directory,'reproduction-results.json'),JSON.stringify({schema:'deepbom.library_reproduction_run.v1',generated_at:new Date().toISOString(),results},null,2));console.log(JSON.stringify(results));
