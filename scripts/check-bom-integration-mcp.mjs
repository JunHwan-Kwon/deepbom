import assert from 'node:assert/strict';
import {spawn,spawnSync} from 'node:child_process';
import {createInterface} from 'node:readline';
import {readFile,writeFile,chmod} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {audit} from '../sdk/index.mjs';
import {routeChatGptMcp} from '../worker/chatgpt-mcp.js';
import {routeClaudeMcp} from '../worker/claude-mcp.js';
const dir='.local-validation/bom-integration-20261207';
const model=path.resolve('web/samples/gpu_partition_probe.onnx'),product=path.resolve('web/guides/reference/bom-integration/software-example.cdx.json');
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const modelSha=sha(await readFile(model)),productSha=sha(await readFile(product));
const child=spawn(process.execPath,['bin/deepbom.mjs','mcp'],{env:{...process.env,DEEPBOM_MCP_ALLOWED_ROOTS:process.cwd()},stdio:['pipe','pipe','pipe']});
let id=0,diagnostics='',passed=0;
const pending=new Map();
child.stderr.on('data',b=>{diagnostics+=b.toString();});
createInterface({input:child.stdout}).on('line',line=>{const msg=JSON.parse(line);if(msg.id&&pending.has(msg.id)){pending.get(msg.id)(msg);pending.delete(msg.id);}});
const rpc=(method,params={})=>new Promise((resolve,reject)=>{const key=++id;const timer=setTimeout(()=>reject(Error('MCP timed out: '+diagnostics)),120000);pending.set(key,msg=>{clearTimeout(timer);if(msg.error)reject(Error(JSON.stringify(msg.error)));else resolve(msg.result);});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id:key,method,params})+'\n');});
const call=args=>rpc('tools/call',{name:'deepbom_export_bom',arguments:args});
try{
 await rpc('initialize',{protocolVersion:'2025-11-25',capabilities:{},clientInfo:{name:'bom-integration-test',version:'1'}});
 child.stdin.write(JSON.stringify({jsonrpc:'2.0',method:'notifications/initialized'})+'\n');
 const tools=(await rpc('tools/list')).tools;assert(tools.some(t=>t.name==='deepbom_export_bom'));passed++;
 for(const format of ['cyclonedx','spdx','spdx-3.0.1']){
  const result=await call({path:model,output_format:format,expected_sha256:modelSha});assert(!result.isError,JSON.stringify(result));
  const resource=result.content.find(c=>c.type==='resource').resource,bytes=Buffer.from(resource.blob,'base64'),doc=JSON.parse(bytes);
  assert.equal(result.structuredContent.file_sha256,sha(bytes));assert.equal(result.structuredContent.byte_length,bytes.length);
  assert(!Object.hasOwn(result.structuredContent,'data_base64'));assert.equal(result.structuredContent.merged,false);
  if(format==='cyclonedx')assert.equal(doc.specVersion,'1.7');else if(format==='spdx')assert.equal(doc.spdxVersion,'SPDX-2.3');else assert(Array.isArray(doc['@graph']));passed++;
 }
 const result=await call({path:model,product_bom:product,expected_sha256:modelSha,expected_bom_sha256:productSha,relationship:'dependency'});
 assert(!result.isError,JSON.stringify(result));assert.equal(result.structuredContent.merged,true);
 const doc=JSON.parse(Buffer.from(result.content.find(c=>c.type==='resource').resource.blob,'base64'));
 const added=doc.components.find(c=>c.type==='machine-learning-model');assert(added);
 assert(doc.dependencies.find(d=>d.ref==='example-product').dependsOn.includes(added['bom-ref']));
 assert(added.properties.some(p=>p.name==='deepbom:integration:sourceBom'));
 await writeFile(dir+'/mcp-merged.cdx.json',JSON.stringify(doc,null,2));passed++;
 for(const bad of [
  {path:model,product_bom:product,expected_bom_sha256:'0'.repeat(64)},
  {path:model,expected_sha256:'0'.repeat(64)},
  {path:model,product_bom:product,output_format:'spdx'},
  {path:model,product_bom:product,relationship:'inferred'},
  {path:model,product_bom:'/etc/passwd'},
  {path:model,undeclared:true},
 ]){assert.equal((await call(bad)).isError,true);passed++;}
 const sdk=await audit(model,{output:'cyclonedx',mergeBom:product,bomRelationship:'dependency',expectedBomSha256:productSha});
 assert.equal(sdk.components.filter(c=>c.type==='machine-learning-model').length,1);passed++;
 const mismatch=spawnSync(process.execPath,['bin/deepbom.mjs','audit',model,'--output-format','cyclonedx','--merge-bom',product,'--expected-bom-sha256','0'.repeat(64)],{encoding:'utf8'});
 assert.notEqual(mismatch.status,0);assert.match(mismatch.stderr,/Product BOM SHA-256 mismatch/);passed++;
 const before=await readFile(product);
 const overwrite=spawnSync(process.execPath,['bin/deepbom.mjs','audit',model,'--output-format','cyclonedx','--merge-bom',product,'-o',product],{encoding:'utf8'});
 assert.notEqual(overwrite.status,0);assert.deepEqual(await readFile(product),before);passed++;
 const launcher='/tmp/deepbom-bom-integration-engine';
 const quote=s=>"'"+s.replaceAll("'","'\\''")+"'";
 const launch='#!/bin/sh\nexec '+quote(process.execPath)+' '+quote(path.resolve('bin/deepbom.mjs'))+' "$@"\n';await writeFile(launcher,launch);await chmod(launcher,0o700);
 const python=spawnSync('python',['-c','import deepbom,sys; b=deepbom.audit(sys.argv[1],output="cyclonedx",merge_bom=sys.argv[2],bom_relationship="dependency"); assert any(c["type"]=="machine-learning-model" for c in b["components"]); print("Python BOM integration passed")',model,product],{encoding:'utf8',env:{...process.env,PYTHONPATH:path.resolve('channels/python/src'),DEEPBOM_ENGINE:launcher,DEEPBOM_ENGINE_SHA256:sha(Buffer.from(launch)),DEEPBOM_RUNTIME_ASSET_DIR:path.resolve('pkg')}});
 assert.equal(python.status,0,python.stderr);passed++;
 const file={file_id:'file-model',download_url:'https://files.oaiusercontent.com/model.onnx',file_name:'model.onnx'};
 const productFile={file_id:'file-product',download_url:'https://files.oaiusercontent.com/product.json',file_name:'product.json'};
 for(const [route,url,args]of [[routeChatGptMcp,'https://deepbom.org/mcp',{file,product_bom:productFile,relationship:'inventory',expected_sha256:modelSha}],[routeClaudeMcp,'https://deepbom.org/mcp/claude',{}]]){
  const response=await route(new Request(url,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method:'tools/call',params:{name:'deepbom_export_bom',arguments:args}})}));
  const body=await response.json();assert(!body.error,JSON.stringify(body));assert(!body.result.isError,JSON.stringify(body));
  if(args.file){assert.equal(body.result._meta['openai/productBom'].file_id,'file-product');assert.equal(body.result._meta['deepbom/bomExport'],true);}
  passed++;
 }
 await writeFile(dir+'/mcp-validation.json',JSON.stringify({passed,channels:['stdio MCP','ChatGPT MCP','Claude MCP','CLI','Node SDK','Python SDK']},null,2));
 console.log('BOM integration MCP/CLI/SDK: '+passed+' checks passed; native file resources and digest-bound merges verified.');
}finally{child.kill('SIGTERM');}
