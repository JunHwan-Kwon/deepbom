import {browserTestSite} from './browser-launch.mjs';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {chromium} from 'playwright';
import {validateStandardBom} from '../web/lib/bom-input.js';
import {embeddedEvidence,decodeEvidenceBlock} from '../web/lib/bom-variants.js';
const site=await browserTestSite(process.argv[2]);
const base=site.url;
const browser=await chromium.launch({headless:true,args:['--no-sandbox']}),page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
page.on('pageerror',e=>errors.push(e.message));
try{
 await page.goto(base);await page.locator('#dropzone').dispatchEvent('pointerdown');await page.locator('#fileInput').focus();
 await page.waitForFunction(()=>document.querySelector('#status')?.textContent==='Ready',null,{timeout:60000});
 if(await page.locator('#agreementBackdrop').isVisible()){await page.locator('#privacyAgree').check();await page.locator('#acceptAgreement').click();}
 await page.locator('#fileInput').setInputFiles('scripts/fixtures/artifact-metadata/observable.onnx');await page.waitForFunction(()=>!document.querySelector('#runAudit').disabled);await page.locator('#runAudit').click();
 await page.waitForFunction(()=>/audit run complete|Audit failed/i.test(document.querySelector('#status').textContent),null,{timeout:60000});assert.match(await page.locator('#status').textContent(),/audit run complete/i);
 await page.locator('[data-workflow-step="output"]').click();await page.locator('[data-module-tab="export_contracts"]').click();
 let canonicalAnalysis;
 for(const [standard,button]of [['cyclonedx-1.7','downloadCycloneDxEvidence'],['spdx-2.3','downloadSpdxInventory'],['spdx-3.0.1','downloadSpdx30Inventory']]){
  for(const variant of ['standard','extended']){
   await page.locator('#bomExportVariant').selectOption(variant);const waiting=page.waitForEvent('download');await page.locator('#'+button).click();const download=await waiting;
   assert(download.suggestedFilename().includes(variant));const doc=JSON.parse(await readFile(await download.path(),'utf8'));validateStandardBom(doc,standard);
   if(variant==='standard')assert(!JSON.stringify(doc).includes('deepbom:'));
   else {const restored=await decodeEvidenceBlock(embeddedEvidence(doc).blocks[0]);assert.equal(restored.analysis.format,'onnx');assert(restored.analysis.tensors.length>0);if(canonicalAnalysis)assert.deepEqual(restored.analysis,canonicalAnalysis);else canonicalAnalysis=restored.analysis;}
  }
 }
 await page.setViewportSize({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Mobile overflow');assert.deepEqual(errors,[]);
 console.log('Browser: six actual downloads, native validation, identical complete analysis across formats, filenames and mobile layout passed');
}finally{await browser.close();await site.close();}
