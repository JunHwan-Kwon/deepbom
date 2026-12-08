import assert from 'node:assert/strict';
import {readFile,mkdir} from 'node:fs/promises';
import {chromium} from 'playwright';
import {sha256} from './major-model-evidence-lib.mjs';
const base=process.argv[2]||'http://127.0.0.1:8799',dir='corpus/major-model-evidence-2026-12-08';
const summary=JSON.parse(await readFile(`${dir}/summary.json`,'utf8'));
const inspection=JSON.parse(await readFile('web/evaluate/models/inspection-progress.json','utf8'));
const hashes=JSON.parse(await readFile(`${dir}/checksums.json`,'utf8'));
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({viewport:{width:1440,height:1000}}),page=await context.newPage(),errors=[];
page.on('pageerror',e=>errors.push(e.message));
try{
 assert.equal((await page.goto(base+'/evaluate/models/')).status(),200);
 await page.waitForFunction(count=>document.querySelectorAll('#modelRows tr').length===count,inspection.models.length);
 assert.equal(await page.locator('html').getAttribute('lang'),'en');
 assert.equal(await page.locator('#modelRows a[href$=".standard.json"]').count(),inspection.models.length*3);
 assert.equal(await page.locator('#modelRows a[href$=".extended.json"]').count(),inspection.models.length*3);
 assert.equal(await page.locator('h1').textContent(),'Inspect the model. Retain the evidence.');
 assert.equal(await page.locator('#modelRows a').filter({hasText:'Download complete structure'}).count(),inspection.models.length);
 assert.equal(await page.locator('#modelRows a').filter({hasText:'Full payload receipt:'}).count(),inspection.models.reduce((n,m)=>n+m.payload_files.length,0));
 assert.equal(await page.locator('#modelRows a[href*="/payload-checks/"][href$=".standard.json"]').count(),inspection.models.filter(m=>m.bom_directory).length*3);
 const complete=inspection.models.find(m=>m.payload_status==='complete');
 await page.locator('#modelSearch').fill(complete.repository);
 const currentText=await page.locator('#modelRows').textContent();
 assert(currentText.includes('Every selected weight file scanned'));
 assert(!currentText.includes('Payload values not scanned'));
 await page.locator('#modelSearch').fill('');

 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
 await page.locator('#modelSearch').fill('Qwen4');assert.equal(await page.locator('#modelRows tr').count(),2);
 await page.locator('#modelSearch').fill('Llama-3.2-1B-Instruct');assert.equal(await page.locator('#modelRows tr').count(),0);
 assert.equal(await page.locator('#modelFilter option[value=access_restricted]').count(),0);
 await page.locator('#modelSearch').fill('bge-m3');assert.equal(await page.locator('#modelRows .evidence-badge').textContent(),'Selected artifacts');
 const listing=await context.request.get(base+'/evaluate/models/inspection-progress.json');assert.deepEqual(await listing.json(),inspection);assert(!inspection.models.some(m=>m.repository==='meta-llama/Llama-3.2-1B-Instruct'));
 await page.locator('#modelSearch').fill('');
 await page.locator('#modelFilter').selectOption('attention');
 assert(await page.locator('#modelRows').textContent().then(t=>t.includes('Kimi-K3')&&!t.includes('bge-m3')));
 await page.locator('#modelFilter').selectOption('');
 for(const item of hashes.files){
  const response=await context.request.get(base+`/evidence/models/2026-12-08/${item.file}`);
  assert.equal(response.status(),200,item.file);assert.equal(sha256(await response.body()),item.sha256,item.file);
 }
 const out=process.env.DEEPBOM_MODEL_EVIDENCE_SCREENSHOTS;
 if(out){await mkdir(out,{recursive:true});await page.screenshot({path:out+'/models-desktop.png'});}
 await page.setViewportSize({width:390,height:844});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Mobile page overflow');
 await page.locator('#modelSearch').fill('CLIP');assert.equal(await page.locator('#modelRows tr').count(),1);
 await page.locator('#modelRows summary').click();assert(await page.locator('#modelRows').textContent().then(t=>t.includes('pytorch_checkpoint')));
 if(out)await page.screenshot({path:out+'/models-mobile.png'});
 assert.deepEqual(errors,[]);
 console.log('Model evidence browser: desktop/mobile layout, model search, analyzed-only listing, current downloads and limit filters, checkpoint detail and exact download hashes passed.');
}finally{await browser.close();}
