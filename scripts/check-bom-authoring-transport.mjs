import assert from 'node:assert/strict';
import {validateRemoteBomInput} from '../web/lib/bom-authoring-transport.js';
import {routeChatGptMcp} from '../worker/chatgpt-mcp.js';
import {routeClaudeMcp} from '../worker/claude-mcp.js';
const input={schema:'deepbom.bom_input.v1',standard:'cyclonedx-1.7',artifact_sha256:'a'.repeat(64),artifact_set_sha256:null,source:{name:'test',uri:null},subject:{supplier:{name:'Publisher'}},document:{},authoring:{claim_sources:[{input_pointer:'/subject/supplier',source:'urn:publisher',revision_or_sha256:null,locator:'release',claim:'Synthetic publisher',status:'DECLARED_UNVERIFIED'}],unresolved:[]}};
const markdown='# Publisher sources\n\n```deepbom-bom-input\n'+JSON.stringify(input)+'\n```';
const valid={bom_input:markdown,output_format:'cyclonedx'};validateRemoteBomInput(valid);
let negatives=0;
for(const args of [{bom_input:'x'.repeat(65537)},{bom_input:{}},{...valid,output_format:'spdx'},{...valid,expected_sha256:'b'.repeat(64)},{output_format:'spdx',product_bom:{}},{bom_input:JSON.stringify({...input,artifact_sha256:'unknown'})},{bom_input:JSON.stringify({...input,authoring:{claim_sources:[],unresolved:[]}})}]){assert.throws(()=>validateRemoteBomInput(args));negatives++;}
for(const [route,chat]of [[routeChatGptMcp,true],[routeClaudeMcp,false]]){
 const args=chat?{...valid,file:{file_id:'file_test',download_url:'https://files.oaiusercontent.com/model.onnx'},delivery:'chat'}:valid;
 const req=new Request('https://deepbom.org/mcp'+(chat?'':'/claude'),{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method:'tools/call',params:{name:'deepbom_export_bom',arguments:args}})});
 const body=await(await route(req)).json();assert(!body.error,JSON.stringify(body.error));
 assert(!body.result.isError);
 if(chat){assert.equal(body.result._meta['deepbom/bomOptions'].bom_input,markdown);assert.equal(body.result._meta['deepbom/bomOptions'].delivery,'chat');}
 assert.match(JSON.stringify(body.result.structuredContent),/awaiting|browser_analysis_started/,'Opening a panel must not claim a completed BOM');
}
console.log(JSON.stringify({status:'pass',remote_protocols:2,negative_cases:negatives,completed_file_not_invented:true}));
