// Bounded, read-only production probe. No model upload or analysis execution.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir,writeFile} from 'node:fs/promises';
import {dirname} from 'node:path';
const base=process.env.DEEPBOM_LIVE_URL||'https://deepbom.org',rows=[],report={observed_at:new Date().toISOString(),base,checks:rows};
async function read(path,options={},binary=false){
 const start=performance.now();
 const response=await fetch(new URL(path,base),{...options,headers:{'x-deepbom-usage-test':'1',...options.headers},signal:AbortSignal.timeout(30000),cache:'no-store'});
 const row={path,status:response.status,elapsed_ms:Math.round(performance.now()-start)};rows.push(row);assert.equal(response.status,200,path);
 let bytes=0;const chunks=[];for await(const chunk of response.body){bytes+=chunk.byteLength;assert(bytes<=8*1024*1024,'Probe response exceeds 8 MiB');chunks.push(chunk);}row.bytes=bytes;const body=Buffer.concat(chunks);return binary?body:body.toString('utf8');
}
function exportedString(source,name){
 const alias=source.match(new RegExp('([\\w$]+) as '+name+'(?:[,}])'))?.[1]||name;
 return source.match(new RegExp('(?:^|[;,])\\s*(?:(?:export\\s+)?const\\s+)?'+alias.replaceAll('$','\\$')+'\\s*=\\s*"([^"]+)"'))?.[1];
}
try{
 for(const path of ['/','/search/','/get-started/'])assert.match(await read(path),/DEEPBOM/i);
 const config=await read('/web/lib/app-config.js'),version=exportedString(config,'ANALYZER_SEMANTIC_VERSION');assert(version,'Runtime version missing');report.version=version;
 const metadata=await read('/web/lib/build-metadata.js');report.source_commit=exportedString(metadata,'ANALYZER_BUILD_COMMIT');assert(report.source_commit,'Build identity missing');
 if(process.env.DEEPBOM_EXPECT_COMMIT)assert.equal(report.source_commit,process.env.DEEPBOM_EXPECT_COMMIT);
 const catalog=JSON.parse(await read('/search/data/catalog.json')),discovery=JSON.parse(await read('/web/data/discovery.json'));assert.equal(discovery.search_snapshot,catalog.snapshot);assert(discovery.entries.length>0);
 const index=await read('/search/data/'+catalog.index.file,{},true);assert.equal(createHash('sha256').update(index).digest('hex'),catalog.index.sha256,'Catalog index identity drift');
 for(const path of ['/mcp','/mcp/claude']){
  const rpc=async(method,params={})=>{const response=JSON.parse(await read(path,{method:'POST',headers:{'Content-Type':'application/json',Accept:'application/json, text/event-stream'},body:JSON.stringify({jsonrpc:'2.0',id:1,method,params})}));assert(!response.error,JSON.stringify(response.error));return response.result;};
  const init=await rpc('initialize',{protocolVersion:'2025-11-25',capabilities:{},clientInfo:{name:'deepbom-health-probe',version:'1'}});assert.equal(init.serverInfo.version,version);
  const result=await rpc('tools/list');assert(result.tools.length>0);assert.equal(new Set(result.tools.map(t=>t.name)).size,result.tools.length);
 }
 report.status='passed';
}catch(error){report.status='failed';report.error=error.message;process.exitCode=1;}
if(process.env.DEEPBOM_HEALTH_OUTPUT){await mkdir(dirname(process.env.DEEPBOM_HEALTH_OUTPUT),{recursive:true});await writeFile(process.env.DEEPBOM_HEALTH_OUTPUT,JSON.stringify(report,null,2)+'\n');}
console.log(JSON.stringify(report,null,2));
