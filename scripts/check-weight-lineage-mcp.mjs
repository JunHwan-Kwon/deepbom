import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {resolve} from 'node:path';
import {writeFile} from 'node:fs/promises';
import {embeddedEvidence,decodeEvidenceBlock} from '../web/lib/bom-variants.js';
import {validateStandardBom} from '../web/lib/bom-input.js';
const child=spawn(process.execPath,['bin/deepbom.mjs','mcp'],{env:{...process.env,DEEPBOM_MCP_ALLOWED_ROOTS:process.cwd()},stdio:['pipe','pipe','pipe']});
let next=0,diagnostics='';const pending=new Map();
child.stderr.on('data',b=>diagnostics+=b);
createInterface({input:child.stdout}).on('line',line=>{const r=JSON.parse(line);if(pending.has(r.id)){pending.get(r.id)(r);pending.delete(r.id);}});
const rpc=(method,params)=>new Promise((resolve,reject)=>{const id=++next,timer=setTimeout(()=>reject(Error('MCP timeout: '+diagnostics)),120000);pending.set(id,r=>{clearTimeout(timer);r.error?reject(Error(JSON.stringify(r.error))):resolve(r.result);});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id,method,params})+'\n');});
try{
 await rpc('initialize',{protocolVersion:'2025-11-25',capabilities:{},clientInfo:{name:'weight-lineage-test',version:'1'}});
 child.stdin.write(JSON.stringify({jsonrpc:'2.0',method:'notifications/initialized'})+'\n');
 const baseline=resolve('.local-validation/weight-lineage/fp32.onnx'),candidate=resolve('.local-validation/weight-lineage/int8.onnx');
 const listed=await rpc('tools/list',{});assert(listed.tools.some(t=>t.name==='deepbom_lineage'));
 const direct=await rpc('tools/call',{name:'deepbom_lineage',arguments:{baseline,candidate}});assert(!direct.isError,JSON.stringify(direct));assert.equal(direct.structuredContent.coverage.matched,121);
 const controls=resolve('.local-validation/weight-lineage/mcp-controls.json');
 await writeFile(controls,JSON.stringify({schema:'deepbom.lineage_controls.v1',controls:[]}));
 for(const name of ['deepbom_lineage','deepbom_diff']){
   const controlled=await rpc('tools/call',{name,arguments:{baseline,candidate,lineage_controls:controls,lineage_bias_method:"nearest_even"}});
   assert(!controlled.isError,JSON.stringify(controlled));
   const receipt=name==='deepbom_lineage'?controlled.structuredContent:controlled.structuredContent.weight_lineage;
   assert.equal(receipt.hypothesis.bias_method,'nearest_even');
   assert.equal(receipt.control_comparison.schema,'deepbom.lineage_control_comparison.v1');
   assert.deepEqual(receipt.control_comparison.controls,[]);
   const blocked=await rpc('tools/call',{name,arguments:{baseline,candidate,lineage_controls:'/etc/passwd'}});
   assert(blocked.isError,'control receipts must obey allowed roots');
 }
 for(const name of ['deepbom_lineage','deepbom_diff']){const r=await rpc('tools/call',{name,arguments:{baseline,candidate,lineage_policy:'candidate_parameters'}});assert(!r.isError,JSON.stringify(r));assert.equal((name==='deepbom_lineage'?r.structuredContent.policy:r.structuredContent.weight_lineage_policy).decision,'ACCEPT');}
 const diff=await rpc('tools/call',{name:'deepbom_diff',arguments:{baseline,candidate}});
 assert(!diff.isError,JSON.stringify(diff));assert.equal(diff.structuredContent.weight_lineage.coverage.matched,121);
 const qat=await rpc('tools/call',{name:'deepbom_diff',arguments:{baseline,candidate,lineage_method:'qat'}});
 assert(!qat.isError,JSON.stringify(qat));assert.equal(qat.structuredContent.weight_lineage.status,'incomplete');
 const bom=await rpc('tools/call',{name:'deepbom_export_bom',arguments:{path:candidate,lineage_baseline:baseline,lineage_controls:controls,lineage_bias_method:'nearest_even',output_format:'cyclonedx'}});
 assert(!bom.isError,JSON.stringify(bom));
 const document=JSON.parse(Buffer.from(bom.content.find(c=>c.type==='resource').resource.blob,'base64'));
 validateStandardBom(document,'cyclonedx-1.7');
 const decoded=await decodeEvidenceBlock(embeddedEvidence(document).blocks[0]);
 assert.equal(decoded.analysis.weight_lineage.coverage.matched,121);
 assert.equal(decoded.analysis.weight_lineage.hypothesis.bias_method,'nearest_even');
 assert.deepEqual(decoded.analysis.weight_lineage.control_comparison.controls,[]);
 const rejected=await rpc('tools/call',{name:'deepbom_export_bom',arguments:{path:candidate,lineage_baseline:'/etc/passwd'}});
 assert(rejected.isError,'baseline must obey MCP allowed roots');
 console.log('MCP lineage passed: paired diff, QAT boundary, downloadable BOM receipt and allowed-root rejection.');
}finally{child.kill('SIGTERM');}
