import assert from 'node:assert/strict';
import {readFile,mkdir} from 'node:fs/promises';
import {resolve} from 'node:path';
import {chromium,webkit} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const records=JSON.parse(await readFile('web/evaluate/models/inspection-progress.json'));
const entries=JSON.parse(await readFile('web/data/discovery.json')).entries.filter(e=>e.kind==='model');
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.LIVE_URL||process.argv[2]||'http://127.0.0.1:'+server.address().port;
const engine=process.env.BROWSER==='webkit'?webkit:chromium;
const browser=await engine.launch({headless:true,...(engine===chromium?{args:['--no-sandbox']}:{}),...(process.env.WEBKIT_EXECUTABLE?{executablePath:process.env.WEBKIT_EXECUTABLE}:{})});
const context=await browser.newContext({viewport:{width:1440,height:1000},serviceWorkers:'block'}),page=await context.newPage(),errors=[];
page.on('pageerror',e=>errors.push(e.message));
await context.route('**/*',route=>route.continue({headers:{...route.request().headers(),...(new URL(route.request().url()).origin===new URL(base).origin?{'x-deepbom-usage-test':'1'}:{})}}));
const ready=()=>page.waitForFunction(()=>document.getElementById('status')?.textContent.includes('Catalog ready'),null,{timeout:90000});
try{
 await page.goto(base+'/search/');await ready();
 assert.match(await page.locator('#resultCount').textContent(),new RegExp('^'+entries.length+' model records'));
 assert.equal(await page.locator('header nav a[href="/evaluate/"]').textContent(),'For reviewers');
 const inspectionOnly=entries.find(e=>!e.structure&&records.models.some(m=>m.repository===e.title&&m.revision===e.revision&&m.bom_directory));
 await page.getByRole('searchbox',{name:'Find a model in the atlas'}).fill(inspectionOnly.title);
 assert.match(await page.locator('.atlas-panel').textContent(),/Inspection records/);
 assert.equal(await page.locator('#filter').inputValue(),inspectionOnly.title);
 await page.locator('#filter').fill(inspectionOnly.title);
 await page.locator('#modelRows [data-model-action=evidence]').first().click();
 await page.locator('#inspectionPanel').waitFor();assert.equal(await page.locator('#inspectionTitle').textContent(),inspectionOnly.title);
 assert.equal(await page.getByRole('button',{name:'Compare this model',exact:true}).count(),0,'No invented structural profile');
 assert.equal(new URL(page.url()).hash,'#evidence='+encodeURIComponent(inspectionOnly.id));
 // Preserve all three formats and two contents; download exact recorded bytes.
 const standard=page.getByRole('combobox',{name:'BOM standard',exact:true}),variant=page.getByRole('combobox',{name:'BOM content',exact:true});
 if(!process.env.DEEPBOM_REAL_BOM_DOWNLOADS)await context.route('https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/**',async route=>{
  const path=route.request().url().split('/deepbom/main/')[1];assert(path&&!path.includes('..'));await route.fulfill({contentType:'application/json',body:await readFile(path)});
 });
 for(const format of ['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'])for(const content of ['standard','extended']){
  await standard.selectOption(format);await variant.selectOption(content);
  const href=await page.getByRole('link',{name:'View source JSON',exact:true}).getAttribute('href');
  const file=await readFile(href.split('/deepbom/main/')[1]);
  const download=page.locator('.inspection-downloads button');assert.match(await download.getAttribute('title'),new RegExp('^'+file.length.toLocaleString('en-US')));
  const pending=page.waitForEvent('download');await download.click();assert((await readFile(await(await pending).path())).equals(file));
 }
 await page.reload();await page.locator('#inspectionPanel').waitFor();assert.equal(await standard.inputValue(),'spdx-3.0.1');assert.equal(await variant.inputValue(),'extended');
 const complete=records.models.find(m=>m.payload_status==='complete');
 await page.goto(base+'/evaluate/models/?q='+encodeURIComponent(complete.repository)+'&revision='+complete.revision+'&standard=spdx-2.3&variant=extended');
 await page.locator('#inspectionPanel').waitFor({timeout:90000});assert.equal(new URL(page.url()).pathname,'/search/');assert.equal(await standard.inputValue(),'spdx-2.3');
 assert.match(await page.locator('#inspectionDetails').textContent(),/All selected stored values were scanned/);
 assert.equal(await page.locator('#inspectionDetails a').filter({hasText:'Payload receipt:'}).count(),complete.payload_files.length);
 // A different revision may not inherit the inspection or its six BOM variants.
 const isolated=await page.evaluate(async entry=>{const m=await import('/web/lib/model-inspection-view.js'),store=await m.loadModelInspections();return Boolean(store.get({...entry,revision:'0'.repeat(40)}));},inspectionOnly);assert.equal(isolated,false);
 await page.goto(base+'/search/?q=MiniMax-M3.1-Flash&standard=spdx-2.3&variant=extended');await page.locator('#inspectionPanel').waitFor({timeout:90000});assert.match(await page.locator('.inspection-downloads button').textContent(),/MB/);
 await variant.selectOption('standard');assert.match(await page.locator('.inspection-downloads button').textContent(),/KB/);
 for(const width of [320,390,768,1440])for(const theme of ['light','dark']){await page.setViewportSize({width,height:900});await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Layout '+width+' '+theme);}
 const graph=entries.find(e=>e.title==='google/tflite-mobilenet-v2-int8');
 await page.goto(base+'/search/#atlas='+encodeURIComponent(graph.id));await page.locator('.atlas-panel').getByRole('button',{name:'Inspection & BOM',exact:true}).click();
 await page.locator('#inspectionPanel').waitFor();assert.equal(await page.locator('#inspectionTitle').textContent(),graph.title);
 assert.match(await page.locator('#inspectionDetails').textContent(),/Full payload inspection is not established/);
 const recorded=page.waitForEvent('download');await page.getByRole('button',{name:'Download recorded BOM',exact:true}).click();assert((await readFile(await(await recorded).path())).equals(await readFile('web'+graph.bom)));
 assert(await page.getByRole('button',{name:'Compare this model',exact:true}).isVisible());
 await page.getByRole('button',{name:'Compare this model',exact:true}).click();await page.waitForFunction(()=>!document.querySelector('#queryPanel').hidden&&!document.querySelector('#localFiles').disabled,null,{timeout:90000});
 assert.match(await page.locator('#selectedTitle').textContent(),/mobilenet/);
 const output=process.env.DEEPBOM_MODEL_EVIDENCE_SCREENSHOTS;if(output){await mkdir(output,{recursive:true});await page.locator('#inspectionPanel').screenshot({path:output+'/unified-evidence.png'});}
 assert.deepEqual(errors,[]);console.log(JSON.stringify({status:'passed',models:entries.length,inspectionRecords:records.models.length,downloads:6,revisionIsolation:true,legacyLinks:true,atlasToEvidenceToComparison:true,themes:['light','dark'],viewports:[320,390,768,1440]}));
}finally{await browser.close();await new Promise(r=>server.close(r));}
