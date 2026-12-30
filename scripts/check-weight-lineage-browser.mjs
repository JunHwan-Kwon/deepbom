import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
import {validateStandardBom} from '../web/lib/bom-input.js';
import {embeddedEvidence,decodeEvidenceBlock} from '../web/lib/bom-variants.js';
import {validateWeightLineage} from '../web/lib/weight-lineage.js';
let base=process.argv[2],server;
if(!base){const source=process.env.DEEPBOM_BROWSER_SOURCE==='1';server=createStaticTestServer(resolve(source?'.':'dist'));server.prependListener('request',req=>{const u=new URL(req.url,'http://local');if(source&&(u.pathname.startsWith('/search/')||u.pathname.startsWith('/guides/')||u.pathname.startsWith('/evaluate/')))u.pathname='/web'+u.pathname;if(u.pathname.endsWith('/'))u.pathname+='index.html';req.url=u.pathname+u.search;});await new Promise(r=>server.listen(0,'127.0.0.1',r));base='http://127.0.0.1:'+server.address().port;}
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({viewport:{width:1440,height:1000},extraHTTPHeaders:{'x-deepbom-usage-test':'1'}}),page=await context.newPage(),errors=[],requests=[];
page.on('pageerror',e=>errors.push(e.message));context.on('request',r=>requests.push({method:r.method(),url:r.url(),body:r.postData()}));
const fixture=name=>({name:'PRIVATE-'+name+'.onnx',mimeType:'application/octet-stream',buffer:null});
async function file(id,name){const f=fixture(name);f.buffer=await readFile('.local-validation/weight-lineage/'+name+'.onnx');await page.locator('#'+id).setInputFiles(f);}
async function run(){await page.locator('#lineageRun').click();await page.waitForFunction(()=>!document.getElementById('lineageRun').disabled,null,{timeout:90000});const error=await page.locator('#lineageStatus').getAttribute('data-error');assert.notEqual(error,'true',await page.locator('#lineageStatus').textContent());}
async function download(id){const pending=page.waitForEvent('download');await page.locator('#'+id).click();return JSON.parse(await readFile(await(await pending).path()));}
try{
 await page.goto(base+'/search/#lineage');await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Catalog ready'),null,{timeout:90000});
 await file('lineageBaseline','fp32');await file('lineageCandidate','int8');await run();
 assert(await page.locator('#lineageReviewDownload').isVisible());
 assert.equal(await page.locator('#lineageProcedures tbody tr').count(),3);assert(await page.locator('#lineageImportance').isDisabled(),'ONNX must not accept an unused GGUF input');
 const suite=await download('lineageSuiteDownload');assert.equal(suite.mode,'storage_planned');assert.equal(suite.entries.length,3);
 for(const row of suite.entries)validateWeightLineage(row.receipt);
 await page.locator('#lineageDetail').selectOption('1');assert.match(await page.locator('#lineageConclusion').textContent(),/Explicit FP32/);await page.locator('#lineageDetail').selectOption('0');
 await page.getByText('Calculation and tensor evidence',{exact:true}).click();
 assert((await page.locator('#lineageCounts').textContent()).includes('121 match'));
 assert.equal(await page.locator('#lineageRows tr').count(),100);await page.locator('#lineageNext').click();assert.equal(await page.locator('#lineageRows tr').count(),21);
 assert.equal(await page.locator('#lineageValueCoverage').textContent(),'1936 / 1936 candidate values assessed');
 await page.locator('#lineageTensorSearch').fill('layer63');
 assert.equal(await page.locator('#lineageRows tr').count(),1);
 assert.equal(await page.evaluate(()=>document.activeElement.id),'lineageTensorSearch');
 await page.locator('#lineageTensorSearch').fill('unknown-layer');assert(await page.locator('#lineageEmpty').isVisible());
 await page.locator('#lineageTensorSearch').fill('');
 const receipt=validateWeightLineage(await download('lineageReceipt'));assert.equal(receipt.coverage.compared_values,'1936');
 for(const [format,standard] of [['cyclonedx','cyclonedx-1.7'],['spdx','spdx-2.3'],['spdx-3.0.1','spdx-3.0.1']]){
  await page.locator('#lineageBomFormat').selectOption(format);const bom=await download('lineageBom');validateStandardBom(bom,standard);
  const evidence=await decodeEvidenceBlock(embeddedEvidence(bom).blocks[0]);assert.equal(evidence.analysis.weight_lineage.receipt_sha256,receipt.receipt_sha256);
  await page.waitForFunction(()=>!document.getElementById('lineageBom').disabled);
 }
 await page.locator('#lineageSearch').click();await page.waitForFunction(()=>document.getElementById('selectedTitle').textContent==='PRIVATE-int8.onnx'&&!document.getElementById('localFiles').disabled,null,{timeout:90000});
 const profile=await download('exportQuery');assert.equal(profile.scope.weight_lineage.receipt_sha256,receipt.receipt_sha256);assert.equal(profile.identity.artifact_sha256,receipt.candidate.sha256);
 // Cancelling destroys the worker's retained analysis; keep receipt download,
 // but require a new comparison before another BOM export.
 await page.locator('#lineageBom').click();await page.locator('#lineageCancel').click();
 await page.waitForFunction(()=>!document.getElementById('lineageReceipt').disabled);
 assert(await page.locator('#lineageBom').isDisabled());assert(await page.locator('#lineageReceipt').isEnabled());
 await run();assert(await page.locator('#lineageBom').isEnabled());
 await file('lineageCandidate','tampered');await run();assert((await page.locator('#lineageCounts').textContent()).includes('1 out of bound'));
 await page.locator('#lineageFilter').selectOption('out_of_bound');assert.equal(await page.locator('#lineageRows tr').count(),1);assert((await page.locator('#lineageRows').textContent()).includes('layer63'));
 await page.locator('#lineageMethod').selectOption('qat');await run();assert((await page.locator('#lineageCounts').textContent()).includes('121 not assessed'));assert.equal(await page.locator('#lineageValueCoverage').textContent(),'0 / 1936 candidate values assessed');
 if(process.env.DEEPBOM_LINEAGE_SCREENSHOT)await page.screenshot({path:process.env.DEEPBOM_LINEAGE_SCREENSHOT,fullPage:true});await page.setViewportSize({width:390,height:844});await page.evaluate(async()=>{scrollTo(0,0);await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),JSON.stringify(await page.evaluate(()=>({scroll:document.documentElement.scrollWidth,inner:innerWidth,x:scrollX,body:document.body.getBoundingClientRect().toJSON(),sizes:[...document.querySelectorAll('main,main>section,#lineageResult,#lineageGraph,.lineage-inputs')].map(e=>({id:e.id,client:e.clientWidth,scroll:e.scrollWidth,style:getComputedStyle(e).overflow})),overflow:[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>innerWidth+1&&!e.closest('.table-wrap,.relationship-graph')).map(e=>({tag:e.tagName,id:e.id,class:e.className,right:e.getBoundingClientRect().right,parent:e.parentElement?.id})).slice(0,15)}))));
 await page.emulateMedia({colorScheme:'dark'});assert.equal(await page.locator('#lineageConclusion').isVisible(),true);
 await page.locator('#lineageCandidate').setInputFiles({name:'bad.onnx',mimeType:'application/octet-stream',buffer:Buffer.from('not onnx')});await page.waitForFunction(()=>document.getElementById('lineageStatus').dataset.error==='true');assert(await page.locator('#lineageRun').isEnabled());
 await file('lineageCandidate','int8');await page.locator('#lineageMethod').selectOption('nearest_even');await run();assert((await page.locator('#lineageCounts').textContent()).includes('121 match'));
 // The same browser workflow reads actual values from other supported formats.
 const tf=await readFile('corpus/external-review/fixtures/quant-scale-risk.tflite');
 for(const id of ['lineageBaseline','lineageCandidate'])await page.locator('#'+id).setInputFiles({name:'PRIVATE-local.tflite',mimeType:'application/octet-stream',buffer:tf});
 await run();const tfReceipt=validateWeightLineage(await download('lineageReceipt'));assert(BigInt(tfReceipt.coverage.compared_values)>0n);assert.equal(tfReceipt.status,'consistent');
 await page.locator('#lineageBomFormat').selectOption('cyclonedx');const tfBom=await download('lineageBom');validateStandardBom(tfBom,'cyclonedx-1.7');assert.equal((await decodeEvidenceBlock(embeddedEvidence(tfBom).blocks[0])).analysis.weight_lineage.receipt_sha256,tfReceipt.receipt_sha256);await page.waitForFunction(()=>!document.getElementById('lineageBom').disabled);
 const header=Buffer.from(JSON.stringify({w:{dtype:'F32',shape:[2,2],data_offsets:[0,16]}})),prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(header.length));const safe=Buffer.concat([prefix,header,Buffer.from(new Float32Array([1,2,3,4]).buffer)]);
 for(const id of ['lineageBaseline','lineageCandidate'])await page.locator('#'+id).setInputFiles({name:'PRIVATE-local.safetensors',mimeType:'application/octet-stream',buffer:safe});
 await run();assert.equal(validateWeightLineage(await download('lineageReceipt')).coverage.compared_values,'4');
 const dimensions=await page.evaluate(async()=>{
  const {createPairedDriftPanel}=await import('/web/lib/paired-input-drift-panel.js');
  const a={format:'onnx',inputs:[{name:'x',dtype:'FLOAT32',shape:[-1,4],type_proto:{shapeDimensions:[{parameter:'batch'}]}}],outputs:[{dtype:'FLOAT32',shape:[1,2]}]};
  createPairedDriftPanel().prepare({reference:a,deployment:a},new File([],'a'),new File([],'b'));
  const input=document.querySelector('#pairedDriftDimensions input'),result=[];
  for(const v of ['9007199254740992','1']){input.value=v;input.dispatchEvent(new Event('input'));const confirm=document.getElementById('pairedDriftConfirm');confirm.checked=true;confirm.dispatchEvent(new Event('change'));result.push(document.getElementById('pairedDriftRun').disabled);}
  return result;
 });assert.deepEqual(dimensions,[true,false]);
 assert.deepEqual(errors,[]);assert(!requests.some(r=>r.method!=='GET'));assert(!requests.some(r=>r.url.includes('PRIVATE-')||r.body?.includes('PRIVATE-')));
 console.log(JSON.stringify({status:'passed',base,completeComparison:true,oneValueMutation:true,qatBoundary:true,bomSchemas:3,searchReceiptBinding:true,pagination:true,mobile:true,errorRecovery:true,noUpload:true,pageErrors:errors}));
}catch(e){console.error({searchStatus:await page.locator('#status').textContent(),status:await page.locator('#lineageStatus').textContent(),errors,recent:requests.slice(-6)});throw e;}finally{await browser.close();if(server)await new Promise(r=>server.close(r));}
