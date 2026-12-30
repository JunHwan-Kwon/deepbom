import {browserTestSite} from './browser-launch.mjs';
import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {chromium} from 'playwright';
import AdmZip from 'adm-zip';
import {parseIntegrationBom} from '../web/lib/bom-integration.js';
const site=await browserTestSite(process.argv[2]);
const base=site.url,dir='.local-validation/bom-integration-20261207';await mkdir(dir,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--no-sandbox']}),page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
const action=name=>page.locator('#bomIntegration [data-action="'+name+'"]');
const expectedSha=createHash('sha256').update(await readFile('scripts/fixtures/artifact-metadata/observable.onnx')).digest('hex');
async function choose(file){const promise=page.waitForEvent('filechooser');await action('choose-product-bom').focus();await page.keyboard.press('Enter');await (await promise).setFiles(file);await page.waitForFunction(()=>!document.querySelector('#bomIntegration [data-action="choose-product-bom"]').disabled);}
async function download(kind){const wait=page.waitForEvent('download');await action(kind).click();const file=await wait;return {name:file.suggestedFilename(),bytes:await readFile(await file.path())};}
try{
 await page.goto(base+'/');await page.locator('#dropzone').dispatchEvent('pointerdown');await page.locator('#fileInput').focus();
 await page.waitForFunction(()=>document.querySelector('#status')?.textContent==='Ready',null,{timeout:60000});
 if(await page.locator('#agreementBackdrop').isVisible()){await page.locator('#privacyAgree').check();await page.locator('#acceptAgreement').click();}
 await page.locator('#fileInput').setInputFiles('scripts/fixtures/artifact-metadata/observable.onnx');
 await page.waitForFunction(()=>!document.querySelector('#runAudit').disabled);await page.locator('#runAudit').click();
 await page.waitForFunction(()=>/audit run complete|Audit failed/i.test(document.querySelector('#status').textContent),null,{timeout:60000});assert.match(await page.locator('#status').textContent(),/audit run complete/i);
 await page.locator('[data-workflow-step="output"]').click();await page.locator('[data-module-tab="export_contracts"]').click();
 assert(await action('download-merged-bom').isDisabled());
 for(const version of ['1.4','1.5','1.6','1.7']){
  await choose(dir+'/input-'+version+'.cdx.json');assert.match(await action('bom-integration-status').textContent(),/ready to add/);
  const file=await download('download-merged-bom'),doc=await parseIntegrationBom(file.bytes.toString());
  assert.equal(file.name,'product.cdx.json');assert.equal(doc.specVersion,'1.7');assert.equal(doc.metadata.component.name,'existing-product');
  const model=doc.components.find(c=>c.type==='machine-learning-model');assert.equal(model.hashes.find(h=>h.alg==='SHA-256').content,expectedSha);
  assert(model.properties.some(p=>p.name==='deepbom:integration:sourceBom'));
  assert(!doc.dependencies.find(d=>d.ref==='product').dependsOn.includes(model['bom-ref']),'inventory must not imply dependency');
 }
 await page.getByLabel('Model relationship to product').selectOption('dependency');
 const pack=await download('download-integration-zip');assert.equal(pack.name,'deepbom-bom-integration.zip');
 const zip=new AdmZip(pack.bytes);assert.deepEqual(zip.getEntries().map(e=>e.entryName).sort(),['README.md','merge-receipt.json','model-original.cdx.json','product.cdx.json','upload-dependency-track.sh'].sort());
 const merged=JSON.parse(zip.readAsText('product.cdx.json')),receipt=JSON.parse(zip.readAsText('merge-receipt.json'));
 assert.equal(receipt.relationship,'dependency');assert(merged.dependencies.find(d=>d.ref==='product').dependsOn.includes(receipt.model_bom_ref));
 assert.deepEqual(JSON.parse(merged.components.find(c=>c['bom-ref']===receipt.model_bom_ref).properties.find(p=>p.name==='deepbom:integration:sourceBom').value),JSON.parse(zip.readAsText('model-original.cdx.json')));
 assert.match(zip.readAsText('upload-dependency-track.sh'),/DTRACK_API_KEY/);
 await writeFile(dir+'/browser-integration.zip',pack.bytes);
 await choose({name:'duplicate.json',mimeType:'application/json',buffer:Buffer.from('{"bomFormat":"CycloneDX","bomFormat":"CycloneDX"}')});
 assert.match(await action('bom-integration-status').textContent(),/duplicate/);assert(await action('download-merged-bom').isDisabled());
 await choose('web/guides/reference/bom-integration/software-example.cdx.json');
 await page.setViewportSize({width:390,height:844});await page.locator('#bomIntegration').scrollIntoViewIfNeeded();
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile horizontal overflow');
 await page.screenshot({path:dir+'/integration-mobile.jpg',type:'jpeg',quality:75});
 await page.setViewportSize({width:1440,height:1000});await page.locator('#bomIntegration').scrollIntoViewIfNeeded();
 await page.screenshot({path:dir+'/integration-desktop.jpg',type:'jpeg',quality:75});
 await action('clear-product-bom').click();assert(await action('download-merged-bom').isDisabled());
 assert.deepEqual(errors,[]);
 console.log('BOM integration browser passed: four input versions, keyboard chooser, digest conservation, dependency opt-in, five-file ZIP, invalid input, mobile and clear.');
}finally{await browser.close();await site.close();}
