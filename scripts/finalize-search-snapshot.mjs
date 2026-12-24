import {gzipSync} from 'node:zlib';
import {readFile,readdir,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
const [snapshot,root='evidence/search/incremental']=process.argv.slice(2);
if(!snapshot||!/^\d{4}-\d{2}-\d{2}-[a-zA-Z0-9-]+$/.test(snapshot))throw Error('Supply a new dated immutable snapshot ID.');
const sha=b=>createHash('sha256').update(b).digest('hex'),models=[],seen=new Map();
for(const file of (await readdir(`${root}/records`)).filter(n=>n.endsWith('.json')).sort()){
 const row=JSON.parse(await readFile(`${root}/records/${file}`));
 // Header-only inventories have their own pinned catalog; keep graph refreshes separate.
 if(row.evidence?.observation_path?.startsWith(root+'/headers/'))continue;
 if(seen.has(row.id)&&seen.get(row.id)!==row.profile.decoded_sha256)throw Error('Multiple extraction revisions for one identity; explicitly select the reviewed records before publishing.');
 if(!seen.has(row.id)){models.push(row);seen.set(row.id,row.profile.decoded_sha256);}
}
models.sort((a,b)=>a.id.localeCompare(b.id,'en'));
const document={schema:'deepbom.graph_reference_snapshot.v1',snapshot,root,models},bytes=gzipSync(Buffer.from(JSON.stringify(document)+'\n'),{level:9}),file=`evidence/search/graph-records-${snapshot}.json.gz`;
await mkdir('evidence/search',{recursive:true});
try{await writeFile(file,bytes,{flag:'wx'});}catch(e){if(e.code!=='EEXIST'||sha(await readFile(file))!==sha(bytes))throw e;}
const policyPath='config/model-search.v1.json',policy=JSON.parse(await readFile(policyPath));policy.snapshot=snapshot;policy.graph_records=file;await writeFile(policyPath,JSON.stringify(policy,null,2)+'\n');
console.log(JSON.stringify({snapshot,models:models.length,sha256:sha(bytes)}));
