import assert from 'node:assert/strict';
import {initializeNumericalWasm} from '../web/lib/numerical-wasm.js';
import {canonicalJson} from '../web/lib/report-utils.js';
import {sha256TextHex} from '../web/lib/sha256-sync.js';
import {linkReceipts} from '../web/lib/receipt-chain.js';
await initializeNumericalWasm();
import {buildSpdxArtifactDocument} from '../web/lib/spdx-artifact-export.js';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';
import {createStaticTestServer} from './static-test-server.mjs';
const built=process.argv.includes('--dist');
const server=createStaticTestServer(resolve(built?'dist':'.'),{directoryIndexes:true});
if(!built)server.prependListener('request',req=>{if(/^\/(receipts|lineage|evaluate|guides|search)\//.test(req.url))req.url='/web'+req.url;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const base='http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1440,height:1000},serviceWorkers:'block'}),errors=[],writes=[];
page.on('pageerror',e=>{errors.push(e.message);console.error(e.stack);});page.on('request',r=>{if(r.method()!=='GET'&&r.method()!=='HEAD')writes.push(r.url());});
try{
 await page.goto(base+'/receipts/');
 // A slow sample fetch must never replace a later explicit file selection.
 let releaseExample,exampleDone,exampleStarted;const heldExample=new Promise(r=>releaseExample=r),finishedExample=new Promise(r=>exampleDone=r),startedExample=new Promise(r=>exampleStarted=r);
 const examplePath='**/guides/compare-model-artifacts/examples/fine-tuned/evidence.json';
 const exampleBytes=await readFile('web/guides/compare-model-artifacts/examples/fine-tuned/evidence.json');
 await page.route(examplePath,async route=>{exampleStarted();await heldExample;try{await route.fulfill({contentType:'application/json',body:exampleBytes});}catch{}finally{exampleDone();}});
 await page.locator('#try-review').click();await startedExample;
 await page.locator('#evidence-input').setInputFiles({name:'selected-after-example.json',mimeType:'application/json',buffer:exampleBytes});
 releaseExample();await finishedExample;await page.waitForTimeout(150);
 assert.match(await page.locator('#file-order').innerText(),/selected-after-example.json/);
 assert.match(await page.locator('#review-status').innerText(),/1 evidence file/);
 await page.unroute(examplePath);
 await page.locator('#try-review').click();
 await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 await page.locator('#model-input').setInputFiles(['web/samples/model-changes/reference.onnx','web/samples/model-changes/extra-layer.onnx']);await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 assert.match(await page.locator('#review-output').innerText(),/matches_recorded_artifact/);assert.match(await page.locator('#review-output').innerText(),/not_bound_by_this_record/);
 assert.match(await page.locator('#review-output').innerText(),/fine_tune/);assert(await page.locator('.receipt-timeline li').count());
 for(const format of ['json','html','csv','xlsx','docx','bundle','chain']){const downloaded=page.waitForEvent('download');await page.locator('#download-'+format).click();const d=await downloaded;assert.equal(await d.failure(),null);}
 for(const table of ['intake','risk_inputs','soa','evidence_gaps']){
  await page.locator('#csv-table').selectOption(table);await page.waitForTimeout(250);
  const pending=page.waitForEvent('download');await page.locator('#download-csv').click();const download=await pending;
  const content=await readFile(await download.path(),'utf8');assert(content.startsWith('\ufeff"'));assert(download.suggestedFilename().endsWith(table+'.csv'));
 }
 for(const title of ['Supplier intake and SOUP worksheet','Risk-management inputs','Statement of Applicability worksheet','Evidence gaps and unassessed scope'])assert.match(await page.locator('#review-output').innerText(),new RegExp(title));
 for(const kind of ['predetermined-change.json','release-identities.json','log-identities.json','model-inventory.cdx.json','threat-inputs.json']){
  await page.waitForTimeout(250);await page.locator('#attachment-kind').selectOption(kind);const pending=page.waitForEvent('download');await page.locator('#download-attachment').click();const d=await pending;const value=JSON.parse(await readFile(await d.path(),'utf8'));assert(kind.endsWith('.cdx.json')?value.bomFormat==='CycloneDX':value.review_record_sha256?.length===64);
 }
 await page.locator('details').filter({has:page.locator('#lineage-export')}).locator('summary').click();
 const declarations=Array.from({length:await page.locator('.receipt-timeline li').count()},()=>({relationship:'descendant',source:'Authored fixture build record',notes:'Declared example update'}));
 await page.locator('#lineage-relations').fill('[]');await page.locator('#lineage-export').click();await page.waitForFunction(()=>!document.querySelector('#lineage-export').disabled);
 assert(!await page.locator('#review-actions').isHidden(),'a declaration error discarded the review');
 await page.locator('#lineage-relations').fill(JSON.stringify(declarations));
 for(const format of ['cyclonedx','spdx','spdx-3.0.1']){await page.locator('#lineage-format').selectOption(format);const pending=page.waitForEvent('download');await page.locator('#lineage-export').click();const d=await pending;assert.equal(await d.failure(),null);const bom=JSON.parse(await readFile(await d.path(),'utf8'));assert(format==='cyclonedx'?bom.bomFormat==='CycloneDX':format==='spdx'?bom.spdxVersion==='SPDX-2.3':Array.isArray(bom['@graph']));}
 // Chromium limits rapid repeated downloads; this test intentionally exercises eleven exports.
 {await page.waitForTimeout(1200);const pending=page.waitForEvent('download');await page.getByRole('button',{name:'Download a local summary card'}).click();const d=await pending;assert.match(await readFile(await d.path(),'utf8'),/<svg/);}
 await page.locator('#artifactInputDisclosure summary').click();
 await page.locator('#continue-reference').setInputFiles('web/samples/model-changes/reference.onnx');await page.locator('#continue-candidate').setInputFiles('web/samples/model-changes/reference.onnx');await page.locator('#continue-chain').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.includes('chain would be broken'));
 await page.locator('#continue-reference').setInputFiles('web/samples/model-changes/fine-tuned.onnx');await page.locator('#continue-chain').click();
 const comparison=page.frameLocator('#comparisonWorkspace iframe');await comparison.locator('#lineageSwap').waitFor({timeout:90000});await page.waitForFunction(()=>{const f=document.querySelector('#comparisonWorkspace iframe');return f?.contentDocument?.querySelector('#lineageSwap')?.disabled===false;},{},{timeout:90000});
 await comparison.locator('#lineageSwap').click();await page.waitForTimeout(300);
 const widths=await page.locator('#comparisonWorkspace').evaluate(root=>[root.getBoundingClientRect().width,root.querySelector('iframe').getBoundingClientRect().width]);assert(Math.abs(widths[0]-widths[1])<2,'standalone comparison does not fill its container');
 await page.locator('#comparisonWorkspace').getByRole('button',{name:'Back to workspace'}).click();
 await page.locator('#standard-filter').selectOption('ai-act');assert.match(await page.locator('#review-output').innerText(),/continue to learn/);
 for(const theme of ['light','dark']){await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);await page.setViewportSize({width:343,height:800});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile overflow');}
 // Hold a ZIP conversion after work has started, then select new input.
 const staleDownloads=[];const trackDownload=d=>staleDownloads.push(d.suggestedFilename());page.on('download',trackDownload);
 await page.evaluate(()=>{
  const original=Blob.prototype.arrayBuffer;window.reviewArrayBuffer=original;window.reviewZipStarted=false;
  Blob.prototype.arrayBuffer=function(){if(!window.reviewZipStarted){window.reviewZipStarted=true;return new Promise(resolve=>{window.releaseReviewZip=()=>original.call(this).then(resolve);});}return original.call(this);};
 });
 await page.locator('#download-bundle').click();await page.waitForFunction(()=>window.reviewZipStarted);
 await page.locator('#evidence-input').setInputFiles({name:'next-selection.json',mimeType:'application/json',buffer:Buffer.from('{}')});
 await page.evaluate(()=>window.releaseReviewZip());await page.waitForFunction(()=>!document.querySelector('#download-bundle').disabled);
 await page.evaluate(()=>{Blob.prototype.arrayBuffer=window.reviewArrayBuffer;});page.off('download',trackDownload);
 assert.deepEqual(staleDownloads,[],'an invalidated review still downloaded');
 assert.match(await page.locator('#review-status').innerText(),/1 evidence file/);
 await page.locator('#evidence-input').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{}')});await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Select a DEEPBOM'));
 assert(await page.locator('#review-actions').isHidden(),'stale export remained');
 const envelope=JSON.parse(await readFile('reference/cyclonedx/1.7/examples/mobilenet-v2-quant/deepbom_artifact_evidence_envelope.json','utf8'));
 const bom=buildSpdxArtifactDocument(envelope,{version:'2.3',generatedAt:'2026-12-30T00:00:00Z'});
 await page.locator('#evidence-input').setInputFiles({name:'model.spdx.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(bom))});
 await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 const pendingSpdx=page.waitForEvent('download');await page.locator('#download-json').click();
 const importedSpdx=JSON.parse(await readFile(await(await pendingSpdx).path(),'utf8'));
 assert.equal(importedSpdx.artifacts.length,1);assert.equal(importedSpdx.artifacts[0].sha256,envelope.identity.sha256);
 const receipt=JSON.parse(exampleBytes).entries[0].receipt;
 const next=structuredClone(receipt);next.baseline=structuredClone(receipt.candidate);delete next.receipt_sha256;next.receipt_sha256=sha256TextHex(canonicalJson(next));
 const explicit=linkReceipts([receipt,next]);
 await page.locator('#model-input').setInputFiles([]);
 await page.locator('#evidence-input').setInputFiles([
  {name:'duplicate-next-receipt.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(next))},
  {name:'x'.repeat(255)+'😀.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(explicit))}
 ]);
 await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 assert.equal(await page.locator('.receipt-timeline li').count(),2);
 const pendingChain=page.waitForEvent('download');await page.locator('#download-chain').click();
 assert.deepEqual(JSON.parse(await readFile(await(await pendingChain).path(),'utf8')),explicit);
 await page.locator('#evidence-input').setInputFiles([
  {name:'forward.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(explicit))},
  {name:'reverse.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(linkReceipts([next,receipt])))}
 ]);
 await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 assert.equal(await page.locator('.receipt-timeline li').count(),0);
 assert(await page.locator('#download-chain').isHidden(),'conflicting chain still offered a synthetic timeline');
 assert(!await page.locator('#review-actions').isHidden(),'timeline conflict discarded otherwise valid review evidence');
 assert.match(await page.locator('#chain-output').innerText(),/Overlapping chains/);
 const malformed=JSON.parse(exampleBytes);malformed.changes.semantic_diff.weight_lineage={...receipt,receipt_sha256:'0'.repeat(64)};
 delete malformed.changes.semantic_diff.semantic_diff_sha256;malformed.changes.semantic_diff.semantic_diff_sha256=sha256TextHex(canonicalJson(malformed.changes.semantic_diff));
 await page.locator('#evidence-input').setInputFiles({name:'nested-invalid.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(malformed))});
 await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.includes('digest mismatch'));
 assert(await page.locator('#review-actions').isHidden());
 assert.equal(errors.length,0,errors.join('\n'));assert.deepEqual(writes,[],'unexpected outbound write');
 console.log('Reviewer browser: example, worker, standard lineage exports, local card, continuation identity and Swap, standards filter, mobile themes, malformed input, delayed-selection/download cancellation, SPDX 2.3 round trip and no upload passed.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
