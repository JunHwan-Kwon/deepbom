import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {PUBLIC_SAMPLE_MODELS} from '../web/lib/sample-models.js';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.DEEPBOM_LIVE_URL||'http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({args:['--no-sandbox']}),page=await browser.newPage({serviceWorkers:'block',reducedMotion:'reduce'}),errors=[],results=[];
page.on('pageerror',e=>errors.push(e.message));
// Each loop deliberately leaves the previous completed sample.
page.on('dialog',async d=>{assert.equal(d.type(),'beforeunload');await d.accept();});
try{
 for(const [route,samples]of [['/',PUBLIC_SAMPLE_MODELS],[process.env.DEEPBOM_LIVE_URL?'/medical':'/medical.html',PUBLIC_SAMPLE_MODELS.filter(s=>['tflite-mobilenet-v2-int8','gguf-tinymqa-q4','safetensors-nanofable-fp16'].includes(s.id))]]){
  for(const sample of samples.filter(s=>!process.env.SAMPLE_ID||s.id===process.env.SAMPLE_ID)){
   await page.goto(base+route);const chip=page.locator(`[data-entry-sample="${sample.id}"]`),start=Date.now();
   if(await chip.count())await chip.click();else{
    await page.locator('#sampleModelSelect').evaluate(n=>{for(let p=n.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;});
    await page.locator('#sampleModelSelect').focus();await page.locator('#sampleModelSelect').selectOption(sample.id);await page.locator('#trySampleModel').click();
   }
   await page.waitForFunction(()=>['audited','error'].includes(document.body.dataset.workflowState),null,{timeout:180000});
   assert.equal(await page.locator('body').getAttribute('data-workflow-state'),'audited',sample.id+': '+await page.locator('#status').textContent());
   assert.match(await page.locator('#sampleVerificationPanel').textContent(),/verified|match/i,sample.id+' pinned evidence');
   if(route==='/'&&sample.id==='tflite-mobilenet-v2-int8'){
    await page.locator('.workflow-rail').scrollIntoViewIfNeeded();
    for(const step of ['findings','graph','audit','output','input']){const tab=page.locator(`[data-workflow-step=${step}][data-navigation-role=workflow]`),top=(await tab.boundingBox()).y;await tab.click();await page.waitForTimeout(200);assert(Math.abs((await tab.boundingBox()).y-top)<2,step+' tab position');assert(await tab.getAttribute('aria-controls'));}
    await page.locator('[data-workflow-step=output][data-navigation-role=workflow]').click();await page.locator('[data-module-tab=engineering_report]').click();assert(await page.locator('#reportPreview strong').count());assert(await page.locator('#reportPreview details').count());
    await page.locator('[data-workflow-step=audit][data-navigation-role=workflow]').click();await page.locator('#analysisTopic').selectOption('quant-labs');
    for(const [id,view]of [['accumulatorAtlas','integer-safety'],['requantizationFidelity','numerical-abi'],['inputCounterexample','numerical-abi'],['preprocessingRealizability','preprocessing']]){
     await page.locator(`[data-quant-lab-tab=${view}]`).click();const panel=page.locator('#'+id+'Panel');await panel.evaluate(n=>{for(let p=n.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;});await panel.scrollIntoViewIfNeeded();await page.waitForFunction(id=>/independently verified|error|rejected|failed/i.test(document.getElementById(id+'Status').textContent),id,{timeout:60000});assert.match(await page.locator('#'+id+'Status').textContent(),/independently verified/,id);console.log('Verified panel',id);
    }
   }
   if(sample.id==='onnx-mnist-8')assert.equal(await page.locator('#reportTargetSelect').inputValue(),'android_mid_a55','Fresh browser uses the mobile CPU assumption');
   if(sample.id.includes('coreml'))assert(!/XNNPACK/.test(await page.locator('#summaryDecisions').innerText()),'Core ML must not suggest a TFLite delegate');
   results.push({route,id:sample.id,ms:Date.now()-start});console.log(JSON.stringify(results.at(-1)));
  }
 }
 assert.deepEqual(errors,[]);console.log(JSON.stringify({status:'passed',samples:results.length,errors}));
}finally{await browser.close();await new Promise(r=>server.close(r));}
