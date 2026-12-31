import assert from 'node:assert/strict';
import {existsSync,readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {chromium,webkit} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const root=resolve(process.argv[2]||'.'),built=root.endsWith('/dist'),server=createStaticTestServer(root);
server.prependListener('request',req=>{const u=new URL(req.url,'http://local');let n=u.pathname;if(n.endsWith('/'))n+='index.html';if(!existsSync(root+n)&&existsSync(root+'/web'+n))n='/web'+n;req.url=n+u.search;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const origin=`http://127.0.0.1:${server.address().port}`;
const browser=await (process.env.BROWSER==='webkit'?webkit:chromium).launch({headless:true,args:process.env.BROWSER==='webkit'?[]:['--no-sandbox'],...(process.env.BROWSER==='webkit'&&process.env.WEBKIT_EXECUTABLE?{executablePath:process.env.WEBKIT_EXECUTABLE}:{})});const context=await browser.newContext({viewport:{width:390,height:844},serviceWorkers:'block'}),page=await context.newPage(),requests=[],errors=[];
context.on('request',r=>requests.push(r.url()));page.on('pageerror',e=>errors.push(e.message));
await context.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
// Isolate the text-catalog retry from the independently tested map loader.
let releaseMap;const mapGate=new Promise(resolve=>{releaseMap=resolve;});
await context.route('**/web/lib/home-model-atlas.js',async route=>{await mapGate;return route.continue();});
try {
 await page.goto(origin+'/web/');
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Empty mobile entry fits before the analyzer is loaded');
 assert.equal(await page.locator('#homeSearchStatus').evaluate(e=>getComputedStyle(e).display),'block','Live result status must exist before results arrive');
 for(const id of ['modelPlan','runAudit','reviewSummaryPanel'])assert.equal(await page.locator('#'+id).isVisible(),false,id);
 assert.equal(await page.locator('#huggingFacePicker').isVisible(),false,'Advanced sources start collapsed');
 assert.equal(await page.locator('.artifact-picker').isVisible(),true);
 assert(await page.evaluate(()=>document.querySelector('#homeSearchStatus').getAttribute('aria-live')==='polite'));
 await page.locator('.site-menu-toggle').waitFor();assert(!await page.locator('header nav[aria-label="Main navigation"]').isVisible());assert((await page.locator('.topbar').boundingBox()).height<100,'Compact phone masthead');
 await page.locator('.site-menu-toggle').click();assert(await page.locator('header nav[aria-label="Main navigation"]').isVisible());await page.keyboard.press('Escape');
 assert(await page.evaluate(()=>document.querySelector('.entry-examples').getBoundingClientRect().bottom<innerHeight),'Entry and examples fit mobile first screen');
 // Recover from a failed catalog request; only the latest query may paint results.
 let catalogRequests=0;
 await context.route('**/web/data/discovery.json',async route=>{catalogRequests++;if(catalogRequests===1)return route.fulfill({status:503,body:'Unavailable'});await new Promise(r=>setTimeout(r,750));return route.continue();});
 await page.locator('#modelNameSearch').fill('classification');await page.waitForFunction(()=>document.getElementById('homeSearchStatus').textContent.includes('Could not load'));
 await page.locator('#modelNameSearch').fill('classification int8');await page.waitForFunction(()=>document.getElementById('homeSearchStatus').textContent.includes('Loading'));
 await page.locator('#modelNameSearch').fill('license:mit');await page.waitForFunction(()=>document.getElementById('homeSearchResults').textContent.includes('declared license: mit'));
 assert.doesNotMatch(await page.locator('#homeSearchResults').textContent(),/Conditions: declared task/);assert.equal(catalogRequests,2,'Concurrent searches share one catalog request');releaseMap();
 await page.locator('#modelNameSearch').fill('int8 <5mb depthwise');await page.locator('#homeSearchResults article').first().waitFor();assert.match(await page.locator('#homeSearchResults').textContent(),/tflite-mobilenet/);
 await page.locator('#modelNameSearch').fill('int8 nnapi');await page.waitForFunction(()=>document.querySelector('#homeSearchResults').textContent.includes('lack evidence'));assert.equal(await page.locator('#homeSearchResults article').count(),0);
 const entries=JSON.parse(readFileSync('web/data/discovery.json')).entries,record=entries.find(e=>e.artifact_sha256&&e.title.includes('mobilenet'));
 await page.locator('#modelNameSearch').fill(record.artifact_sha256);await page.waitForFunction(()=>document.querySelector('#homeSearchResults h3')?.textContent.includes('exact file'));assert.match(await page.locator('#homeSearchResults').textContent(),/mobilenet/);
 await page.locator('#modelNameSearch').fill('https://huggingface.co/onnxmodelzoo/mobilenetv2-12');await page.getByRole('button',{name:'Choose files from this Hugging Face repository'}).waitFor();
 for(const term of ['Q4_K_M','SmolLM2 Q4_K_M','GGUF Q4_K_M',record.artifact_sha256.slice(0,12),'huggingface.co/onnxmodelzoo/mobilenetv2-12']){await page.locator('#modelNameSearch').fill(term);await page.locator('#homeSearchResults article').first().waitFor();assert.equal(new URL(page.url()).searchParams.get('q'),term);}
 await page.locator('#modelNameSearch').fill('Qwen3 8B');await page.locator('.entry-suggestions button').first().waitFor();assert.equal(await page.locator('#homeSearchResults article').count(),0);
 await page.locator('.entry-suggestions button').first().click();await page.locator('#homeSearchResults article').first().waitFor();
 await page.locator('#modelNameSearch').fill('mobilnet');await page.waitForFunction(()=>document.querySelectorAll('.entry-suggestions button').length===3);
 await page.locator('#modelNameSearch').fill('mobilenet');await page.locator('#homeSearchResults article').first().waitFor();
 assert(!requests.some(u=>new URL(u).pathname==='/web/app.js'),'Model name search is independent of analyzer loading');
 assert(!requests.some(u=>u.includes('mobilenet')),'Typing does not send search text');
 assert.equal(new URL(page.url()).searchParams.get('q'),'mobilenet');
 assert.match(await page.locator('#homeSearchStatus').textContent(),/\d+ results/);
 await page.locator('#homeSearchResults article').nth(2).scrollIntoViewIfNeeded();
 const position=await page.evaluate(()=>scrollY);
 const homeURL=page.url();await page.locator('#homeSearchResults article').nth(2).getByRole('button',{name:'Compare',exact:true}).click();await page.frameLocator('#comparisonWorkspace iframe').locator('#queryPanel:not([hidden])').waitFor({timeout:90000});assert.equal(page.url(),homeURL+'#compare');await page.getByRole('button',{name:'← Back to workspace',exact:true}).click();
 await page.waitForFunction(y=>Math.abs(scrollY-y)<12,position);assert.equal(page.url(),homeURL);
 assert.equal(await page.locator('#modelNameSearch').inputValue(),'mobilenet');
 await page.reload();await page.locator('#homeSearchResults article').first().waitFor();
 assert.equal(await page.locator('#modelNameSearch').inputValue(),'mobilenet');
 // The same card layout works for graph artifacts, single weight files and combined inventories.
 const cards=['black-forest-labs/flux-3-image-klein','black-forest-labs/FLUX.2-klein-4b-fp8','mistralai/Mistral-Large-4-1T-A52B','mistralai/Mistral-Large-4-1T-A52B-NVFP4','onnx-community/mediapipe_selfie_segmentation_landscape','openai/whisper-large-v3-turbo'];
 for(const title of cards){
  await page.locator('#modelNameSearch').fill(title);
  const card=page.locator('#homeSearchResults article').filter({has:page.getByRole('heading',{name:title,exact:true})});await card.waitFor();
  assert.equal(await card.locator('.entry-model-facts').count(),1);
  const data=entries.find(e=>e.title===title),graph=data.facts.operator_count!=null;
  assert.match(await card.locator('.entry-composition-caption').textContent(),graph?/Operator composition/:/Storage composition/);
  assert.equal(await card.locator('.entry-operator-legend span').count(),Math.min(6,graph?data.facts.operators.length:data.facts.dtype_inventory.length));
  if(data.structure)assert.equal(await card.getByRole('button',{name:'Compare',exact:true}).count(),1);
  for(const width of [320,1440])for(const theme of ['light','dark']){
   await page.setViewportSize({width,height:1000});await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),title+' card overflow');
   const colors=await card.locator('.entry-operator-glyph span').evaluateAll(es=>es.map(e=>getComputedStyle(e).backgroundColor));assert(colors.every(c=>c!=='rgba(0, 0, 0, 0)'));
  }
 }
 await page.getByRole('button',{name:'Compare',exact:true}).click();
 const embedded=page.frameLocator('#comparisonWorkspace iframe');
 await embedded.locator('#selectedTitle').filter({hasText:'openai/whisper-large-v3-turbo'}).waitFor({timeout:90000});
 assert.equal(await embedded.locator('#scoreBasis').inputValue(),'tensor','Weight-only profiles start with a comparable metric');
 await embedded.getByRole('button',{name:'Browse models by name',exact:true}).click();
 await embedded.locator('[data-model-action=compare]').first().click();await embedded.locator('#comparisonPanel').waitFor();
 assert.match(await embedded.locator('#comparisonStats').textContent(),/Tensor names/);
 assert(!await embedded.locator('#catalog').isVisible(),'Comparison foregrounds the selected pair');
 // Real TFLite graphs exercise the worker and range disclosure at phone width.
 const mobile=entries.find(e=>e.title==='google/tflite-mobilenet-v2-int8'),efficient=entries.find(e=>e.title==='google/tflite-efficientnet-lite0-int8');
 await page.setViewportSize({width:390,height:844});
 let departureGuard=false;page.once('dialog',async dialog=>{departureGuard=dialog.type()==='beforeunload';await dialog.accept();});
 await page.goto(origin+'/search/#model='+encodeURIComponent(mobile.id)+'&compare='+encodeURIComponent(efficient.id));
 assert(departureGuard,'Public structure comparison must warn before leaving its retained result');
 await page.locator('.feature-quantization-ranges > summary').waitFor({timeout:90000});
 await page.locator('.feature-quantization-ranges > summary').click();
 assert.match(await page.locator('.feature-quantization-ranges').textContent(),/zero lower bound 18 · signed \(crosses zero\) 18/);
 assert.equal(await page.locator('.feature-quantization-ranges details[open]').count(),0,'Raw ranges start collapsed');
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Phone comparison overflow');
 await page.screenshot({path:'/tmp/deepbom-mobile-comparison.png'});
 await page.goto(origin+'/web/');
 await page.locator('#modelNameSearch').fill('Mistral-Large-4');await page.waitForFunction(()=>document.querySelectorAll('#homeSearchResults article').length===2);
 await page.screenshot({path:'/tmp/deepbom-entry-facts-dark.png',fullPage:true});
 await page.locator('#modelNameSearch').fill('BAAI/bge-m3');await page.getByText('Metadata only · tensor inventory not recorded',{exact:true}).waitFor();
 assert.doesNotMatch(await page.locator('#homeSearchResults').textContent(),/0 tensors|0\.00 MiB/);
 await page.locator('#modelNameSearch').fill('qwen');await page.waitForFunction(()=>document.querySelector('#homeSearchResults h4')?.textContent.toLowerCase().includes('qwen'));
 const downloadLink=page.locator('#homeSearchResults a').filter({hasText:'Download BOM'}).first(),bomUrl=await downloadLink.getAttribute('href');
 await context.route(bomUrl,r=>r.fulfill({status:200,contentType:'application/json',body:readFileSync((bomUrl.startsWith('/')?'web'+bomUrl:bomUrl.split('/deepbom/main/')[1]))}));
 const downloaded=page.waitForEvent('download');await downloadLink.click();const file=await downloaded;
 assert(readFileSync(await file.path()).equals(readFileSync((bomUrl.startsWith('/')?'web'+bomUrl:bomUrl.split('/deepbom/main/')[1]))),'BOM download preserves the recorded bytes');

 for(const width of [320,390,768,1440]){await page.setViewportSize({width,height:900});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Entry layout overflow at '+width);}
 await page.screenshot({path:'/tmp/deepbom-entry-final.png'});
 await page.locator('#modelNameSearch').fill('');await page.locator('.advanced-artifact-inputs > summary').click();assert(await page.locator('#huggingFacePicker').isVisible());assert(await page.locator('#artifactBundleInput').count()===1);
 for(const route of ['/about/','/search/','/evaluate/models/','/for-agents/',...(built?['/guides/quickstart/']:[])]){
  await page.goto(origin+route);await page.locator('#themeToggle').waitFor();
  assert.deepEqual(await page.locator('header nav[aria-label="Main navigation"] > a').evaluateAll(es=>es.map(e=>e.textContent.trim())),['Compare','Lineage','Receipts','Library','Docs','For reviewers']);
  const before=await page.evaluate(()=>getComputedStyle(document.body).backgroundColor);
  await page.locator('#themeToggle').click();const after=await page.evaluate(()=>getComputedStyle(document.body).backgroundColor);assert.notEqual(before,after,'Theme paints on '+route);
  for(const width of [320,390,1440]){await page.setViewportSize({width,height:900});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route+' overflow at '+width);}
 }
 // About has readable content and working native disclosures without the analyzer.
 await page.goto(origin+'/about/');
 assert.equal(await page.locator('h1').textContent(),'Model evidence for deployment decisions.');
 assert.equal(await page.locator('nav[aria-label="Main navigation"] [aria-current]').count(),0,'About must not mark a different primary destination as current');
 for(const question of await page.locator('.product-about-question summary').all()){
  await question.focus();await page.keyboard.press('Enter');assert(await question.locator('..').locator('p').isVisible());
 }
 await page.screenshot({path:'/tmp/deepbom-about-final.png',fullPage:true});
 assert.equal(await page.locator('script[src$="bootstrap.js"]').count(),0);
 const old=await context.newPage();await old.goto(origin+'/web/#use-cases');await old.waitForURL('**/about/#use-cases');await old.close();
 if(built){
  await page.goto(origin+'/evaluate/models/?q=MiniMax-M3.1-Flash&standard=spdx-2.3&variant=extended');
  const button=page.locator('#inspectionDetails .inspection-downloads button').filter({hasText:'Download BOM'}).first();await button.waitFor();
  const sizes=JSON.parse(readFileSync('web/data/bom-sizes.json'));
  const inspection=JSON.parse(readFileSync('web/evaluate/models/inspection-progress.json'));
  const row=inspection.models.find(m=>m.repository.includes('MiniMax-M3.1-Flash'));
  const size=sizes.directories[row.bom_directory][1][1];assert.equal((await button.getAttribute('title')).split(' bytes')[0],size.toLocaleString('en-US'));
  assert.match(await button.textContent(),/MB/);
  assert(!requests.some(url=>url.includes('spdx-2.3.extended.json')),'Size is shown without fetching the BOM');
  await page.getByRole('combobox',{name:'BOM content',exact:true}).selectOption('standard');assert.match(await button.textContent(),/KB/);
 }
 const nojs=await browser.newContext({javaScriptEnabled:false,viewport:{width:390,height:844}}),staticPage=await nojs.newPage();await staticPage.goto(origin+'/evaluate/models/');assert.equal(await staticPage.locator('#modelRows tr').count(),6);assert.match(await staticPage.locator('#inspectionSnapshot').textContent(),/2026-12-09/);await staticPage.goto(origin+'/about/');assert.equal(await staticPage.locator('.product-use-case').count(),4);assert(await staticPage.getByRole('heading',{name:'Privacy and data handling',exact:true}).isVisible());await nojs.close();
 const early=await context.newPage();let resume;const gate=new Promise(r=>resume=r);
 await early.route('**/bootstrap.js',async route=>{await gate;return route.continue();});
 await early.goto(origin+'/web/',{waitUntil:'commit'});await early.locator('#modelNameSearch').fill('qwen');resume();
 await early.locator('#homeSearchResults article').first().waitFor();await early.close();
 const data=JSON.parse(readFileSync('web/data/discovery.json'));
 for(const row of data.entries)if(row.bom){
  const local=row.bom.startsWith('/search/data/boms/')?'web'+row.bom:row.bom.split('/deepbom/main/')[1];assert(local&&existsSync(local),'BOM file exists: '+row.id);
  if(row.revision.length===64){
   assert.equal(row.revision,row.artifact_sha256,'File-based source identifier');
   const bom=JSON.parse(readFileSync(local));assert([bom.metadata.component,...(bom.components||[])].some(c=>c.hashes?.some(h=>h.alg==='SHA-256'&&h.content===row.artifact_sha256)),'BOM binds exact file');
  }else assert.match(row.revision,/^[a-f0-9]{40}$/,'Pinned repository revision');
 }
 assert.deepEqual(errors,[]);console.log('Entry discovery passed: private name search, model-bound downloads, mobile layout, consistent navigation/theme, and no-JavaScript evidence rows.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
