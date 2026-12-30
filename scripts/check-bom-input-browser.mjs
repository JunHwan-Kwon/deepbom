import {browserTestSite} from './browser-launch.mjs';
import assert from 'node:assert/strict';
import {readFile,mkdir} from 'node:fs/promises';
import {chromium} from 'playwright';
const site=await browserTestSite(process.argv[2]);
const base=site.url,dir='.local-validation/bom-input-20261207';
await mkdir(dir,{recursive:true});const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
async function download(id){const wait=page.waitForEvent('download');await page.locator('#'+id).click();const file=await wait;return JSON.parse(await readFile(await file.path(),'utf8'));}
async function input(value){const chooser=page.waitForEvent('filechooser');await page.locator('#bomInputChoose').focus();await page.keyboard.press('Enter');await (await chooser).setFiles({name:'declaration.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(value))});await page.waitForFunction(()=>!/pending|Validating/.test(document.querySelector('#bomInputStatus').textContent));}
try{
 await page.goto(base+'/');await page.locator('#dropzone').dispatchEvent('pointerdown');await page.locator('#fileInput').focus();
 await page.waitForFunction(()=>document.querySelector('#status')?.textContent==='Ready',null,{timeout:60000});
 if(await page.locator('#agreementBackdrop').isVisible()){await page.locator('#privacyAgree').check();await page.locator('#acceptAgreement').click();}
 await page.locator('#fileInput').setInputFiles('scripts/fixtures/artifact-metadata/observable.onnx');
 await page.waitForFunction(()=>!document.querySelector('#runAudit').disabled);await page.locator('#runAudit').click();
 await page.waitForFunction(()=>/audit run complete|Audit failed/i.test(document.querySelector('#status').textContent),null,{timeout:60000});
 assert.match(await page.locator('#status').textContent(),/audit run complete/i);
 await page.locator('[data-workflow-step="output"]').click();
 await page.locator('[data-module-tab="export_contracts"]').click();
 await page.locator('#bomExportVariant').selectOption('extended');
 for(const [standard,button]of [['cyclonedx-1.7','downloadCycloneDxEvidence'],['spdx-2.3','downloadSpdxInventory'],['spdx-3.0.1','downloadSpdx30Inventory']]){
  await page.locator('#bomInputStandard').selectOption(standard);const declaration=await download('bomInputTemplate');
  assert.match(declaration.artifact_sha256,/^[a-f0-9]{64}$/);
  const example=await (await page.request.get(`${base}/guides/evidence-ir/standards/examples/${standard}.input.json`)).json();
  assert.equal(example.artifact_sha256,declaration.artifact_sha256);assert.equal(example.artifact_set_sha256,declaration.artifact_set_sha256);
  declaration.document=example.document;declaration.subject=example.subject;if(example.ai_package)declaration.ai_package=example.ai_package;
  declaration.source.name='Browser fixture publisher';

  await input(declaration);assert.match(await page.locator('#bomInputStatus').textContent(),/^Ready:/);
  const doc=await download(button);assert(JSON.stringify(doc).includes('DECLARED_UNVERIFIED'));assert(JSON.stringify(doc).includes('Browser fixture publisher'));
  if(standard==='spdx-3.0.1'){
   const source=JSON.parse(await readFile(dir+'/cli-template.json','utf8'));
   assert.equal(source.artifact_sha256,declaration.artifact_sha256);
   declaration.ai_package={source:declaration.source.name,releaseTime:'2026-01-02T00:00:00Z',packageVersion:'7',downloadLocation:'https://example.invalid/model',suppliedBy:{type:'Organization',name:'Browser publisher'}};
   // Actual serialized ONNX version, independently read by the CLI.
   const {audit}=await import('../sdk/index.mjs');declaration.ai_package.packageVersion=(await audit('scripts/fixtures/artifact-metadata/observable.onnx')).metadata.model_version;
   await input(declaration);assert.match(await page.locator('#bomInputStatus').textContent(),/^Ready:/);
   const ai=await download(button);assert(ai['@graph'].some(r=>r.type==='ai_AIPackage'));
   await page.locator('#downloadSpdxInventory').click();await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('differs from the selected output'));
  }
  await input({...declaration,artifact_sha256:'0'.repeat(64)});assert.match(await page.locator('#bomInputStatus').textContent(),/SHA-256 mismatch/);
  await page.locator('#bomInputClear').click();assert.match(await page.locator('#bomInputStatus').textContent(),/No declaration/);
 }
 await page.screenshot({path:dir+'/workspace-desktop.jpg',type:'jpeg',quality:75});await page.setViewportSize({width:390,height:844});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile workspace overflow');
 await page.screenshot({path:dir+'/workspace-mobile.jpg',type:'jpeg',quality:75});assert.deepEqual(errors,[]);
 console.log(JSON.stringify({status:'passed',standards:3,template:true,import:true,downloads:true,aiPackage:true,wrongVersionRejected:true,wrongHashRejected:true,clearAfterError:true,mobile:true,pageErrors:errors}));
}finally{await browser.close();await site.close();}
