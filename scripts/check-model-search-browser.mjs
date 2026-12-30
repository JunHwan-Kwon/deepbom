import assert from 'node:assert/strict';
import {readFile,mkdir} from 'node:fs/promises';
import {resolve} from 'node:path';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
let server,base=process.argv[2];
if(!base){server=createStaticTestServer(resolve('dist'));server.prependListener('request',request=>{const url=new URL(request.url,'http://local');if(url.pathname.endsWith('/')){url.pathname+=url.pathname==='/'?'web/index.html':'index.html';request.url=url.pathname+url.search;}});await new Promise(r=>server.listen(0,'127.0.0.1',r));base=`http://127.0.0.1:${server.address().port}`;}
const out=process.env.DEEPBOM_SEARCH_OUTPUT_DIR;if(out)await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({serviceWorkers:'block',viewport:{width:1440,height:1000},extraHTTPHeaders:{'x-deepbom-usage-test':'1'}}),page=await context.newPage();
await context.route('**/*',route=>new URL(route.request().url()).origin===base?route.continue():route.abort());
const errors=[],requests=[];page.on('pageerror',error=>errors.push(error.message));context.on('request',request=>requests.push({method:request.method(),url:request.url(),body:request.postData()}));
try{
 assert.equal((await page.goto(base+'/search/')).status(),200);await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Catalog ready'),null,{timeout:90000});
 const expectedCatalog=JSON.parse(await readFile('web/search/data/catalog.json'));assert((await page.locator('#catalogStats').textContent()).includes(String(expectedCatalog.scope.indexed_models)));assert.equal(await page.locator('#modelRows tr').count(),12);
 assert(await page.locator('#relationshipPanel').isVisible());assert.equal(await page.locator('.relationship-stage[data-stage=local]').count(),0);
 assert((await page.locator('.relationship-edge-choice[data-kind=arithmetic]').count())>=3);
 assert.doesNotMatch(await page.locator('.relationship-detail').textContent(),/process exit|CLI status/);
 assert.match(await page.locator('.relationship-detail').textContent(),/reference tensors|Full receipt/);
 if(out)await page.screenshot({path:out+'/search-evidence-map.png',fullPage:true});
 await page.locator('#filter').fill('Qwen3 0.8B');assert.match(await page.locator('#modelRows').textContent(),/Qwen3\.5-0\.8B/);
 await page.locator('#filter').fill('8b');assert.doesNotMatch(await page.locator('#modelRows').textContent(),/0\.8B|18B/);
 await page.locator('#filter').fill('zz-no-such-model');assert((await page.locator('#modelRows').textContent()).includes('No models match'));
 await page.locator('#filter').fill('');await page.locator('#publisher').selectOption('BAAI');assert.equal(await page.locator('#modelRows tr').count(),JSON.parse(await readFile('web/data/discovery.json')).entries.filter(e=>e.kind==='model'&&e.title.startsWith('BAAI/')).length);
 await page.locator('#publisher').selectOption('');await page.locator('#sort').selectOption('downloads');assert.equal(await page.locator('#scoreHeading').textContent(),'Hub downloads');
 await page.locator('#filter').fill('Qwen/Qwen3.5-0.8B');await page.locator('#modelRows [data-model-action=query]').first().click();
 await page.waitForFunction(()=>!document.getElementById('queryPanel').hidden&&!document.getElementById('localFiles').disabled,null,{timeout:90000});
 assert.equal(await page.locator('#filter').inputValue(),'');assert((await page.locator('#selectedTitle').textContent()).includes('Qwen3.5-0.8B'));assert.equal(await page.locator('#sort').inputValue(),'similarity');
 assert(await page.locator('#relationshipGraph svg').isVisible());await page.locator('#modelRows [data-model-action=compare]').first().click();
 await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});assert(await page.locator('#comparisonPanel').isVisible());
 assert((await page.locator('#payloadSummary').textContent()).includes('Payload evidence'));assert((await page.locator('#moduleFilter option').count())>1);
 await page.locator('#tensorDetails > summary').click();
 await page.locator('#moduleFilter').selectOption({index:1});await page.waitForFunction(()=>!document.getElementById('moduleSummary').textContent.startsWith('All modules'));
 await page.locator('#tensorFilter').fill('zz-no-tensor');await page.waitForFunction(()=>document.getElementById('tensorRows').textContent.includes('No tensors match'));
 await page.locator('#tensorFilter').fill('');await page.locator('#moduleFilter').selectOption('');await page.waitForFunction(()=>document.getElementById('tensorRows').textContent.includes('Query:'));
 const downloadPromise=page.waitForEvent('download');await page.locator('#exportComparison').click();const download=await downloadPromise;const comparison=JSON.parse(await readFile(await download.path()));
 assert.equal(comparison.schema,'deepbom.model_search_comparison.v1');assert(comparison.rows.length>100);assert(comparison.evidence.query.provenance.length>0);assert.equal(comparison.graph_similarity,null);
 // Graph profiles are independently downloadable and have graph correspondence.
 const tensorSharedURL=page.url();
 await page.locator('#clearQuery').click();await page.waitForFunction(()=>document.getElementById('queryPanel').hidden);
 await page.locator('#filter').fill('google/tflite-mobilenet-v2-int8');await page.locator('#modelRows [data-model-action=query]').first().click();await page.waitForFunction(()=>!document.getElementById('localFiles').disabled&&!document.getElementById('queryPanel').hidden);
 await page.locator('#filter').fill('google/tflite-efficientnet-lite0-int8');
 assert(parseFloat(await page.locator('#modelRows .score').first().textContent())>80);
 for(const basis of ['raw','tensor']){await page.locator('#scoreBasis').selectOption(basis);assert.equal(await page.locator('#modelRows .score').count(),0);assert.match(await page.locator('#modelRows').textContent(),/No shared/);assert(await page.locator('#nextModels').isDisabled());}
 await page.getByRole('button',{name:'Use Format-normalized graph',exact:true}).click();assert.equal(await page.locator('#scoreBasis').inputValue(),'family');
 await page.locator('#scoreBasis').selectOption('skeleton');assert(parseFloat(await page.locator('#modelRows .score').first().textContent())>35);
 await page.locator('#scoreBasis').selectOption('family');

 await page.locator('#clearQuery').click();await page.waitForFunction(()=>document.getElementById('queryPanel').hidden);
 await page.locator('#filter').fill('onnxmodelzoo/mobilenetv2-12');await page.locator('#modelRows [data-model-action=query]').first().click();await page.waitForFunction(()=>!document.getElementById('localFiles').disabled&&!document.getElementById('queryPanel').hidden,null,{timeout:90000});
 assert((await page.locator('#queryLinks').textContent()).includes('Paired-weight receipt'));
 await page.locator('#filter').fill('onnxmodelzoo/resnet50-v1-12');await page.locator('#modelRows [data-model-action=compare]').first().click();await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});
 assert(await page.locator('#graphComparison').isVisible());assert.equal(await page.locator('#graphComparison').getAttribute('open'),null);await page.locator('#graphComparison > summary').click();await page.locator('#graphView').selectOption('compute_skeleton');assert((await page.locator('#graphCoverage').textContent()).includes('Matching edges'));
 assert.equal(await page.locator('#pairEvidence .pair-evidence-card').count(),0,'Unrelated file pair must not inherit model-level receipts');
 await page.locator('#filter').fill('onnxmodelzoo/mobilenetv2-12-int8');
 const retrievalScore=await page.locator('#modelRows .score').first().textContent();
 await page.locator('#modelRows [data-model-action=compare]').first().click();await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});
 assert.equal(await page.locator('#comparisonStats strong').first().textContent(),retrievalScore);
 await page.waitForFunction(()=>document.querySelector('#searchFeatureEvidence')?.dataset.basis==='family');
 const explained=Number(await page.locator('#searchFeatureEvidence').getAttribute('data-similarity'));assert(Math.abs(explained-parseFloat(retrievalScore))<0.011);
 await page.locator('.feature-occurrences summary').click();
 await page.locator('.feature-op[data-shared=true]').first().click();assert((await page.locator('.feature-op[aria-pressed=true]').count())>=2);assert.match(await page.locator('.feature-selection').textContent(),/repeated neighborhoods do not identify unique block pairs/);

 await page.getByRole('button',{name:/Inspect .* arithmetic hypotheses/}).click();
 assert((await page.locator('.relationship-receipts tbody tr').count())>=2);
 assert.match(await page.locator('.relationship-detail').textContent(),/different outcomes/);
 assert.match(await page.locator('.relationship-detail').textContent(),/unmatched reference tensors/);
assert.equal(await page.locator('#tensorDetails').getAttribute('open'),null);assert(!(await page.locator('#tensorDetailsSummary').textContent()).includes('NaN'));
 for(const metric of ['raw','skeleton','tensor','family']){
  await page.locator('#scoreBasis').selectOption(metric);
  if(await page.locator('#modelRows .score').count())assert.equal(await page.locator('#comparisonStats strong').first().textContent(),await page.locator('#modelRows .score').first().textContent());
  else{assert.equal(await page.locator('#comparisonStats strong').first().textContent(),'0.00%');assert.match(await page.locator('#modelRows').textContent(),/No shared/);}
 }
 await page.locator('#filter').fill('google/tflite-mobilenet-v2-int8');await page.locator('#scoreBasis').selectOption('skeleton');
 assert(parseFloat(await page.locator('#modelRows .score').first().textContent())>25);
 assert.match(await page.locator('#scoreHelp').textContent(),/across ONNX and TFLite/);
 await page.locator('#modelRows [data-model-action=compare]').click();await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});
 assert.match(await page.locator('#comparisonStats').textContent(),/Width-independent compute skeleton/);
 assert.equal(await page.locator('#comparisonStats strong').first().textContent(),await page.locator('#modelRows .score').first().textContent());
 for(const width of [320,390,768,1440]){await page.setViewportSize({width,height:900});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Graph comparison must fit viewport '+width);}
 const graphDownload=page.waitForEvent('download');await page.locator('#exportComparison').click();const graphReport=JSON.parse(await readFile(await(await graphDownload).path()));assert(graphReport.graph.raw);assert(graphReport.graph.compute_skeleton);assert(graphReport.graph_similarity.corpus.documents>=30);
 await page.locator('#clearQuery').click();await page.waitForFunction(()=>document.getElementById('queryPanel').hidden);
 await page.locator('#filter').fill('imacdonald/mobilenet_v2_1.0_224-tflite');await page.locator('#modelRows [data-model-action=query]').first().click();await page.waitForFunction(()=>!document.getElementById('localFiles').disabled);
 await page.locator('#filter').fill('google/tflite-mobilenet-v2-int8');await page.locator('#modelRows [data-model-action=compare]').first().click();await page.waitForFunction(()=>!document.getElementById('comparisonPanel').hidden&&document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'));
 assert.match(await page.locator('#orderedDiff').textContent(),/65 proposed operator pairs/);assert.match(await page.locator('#orderedDiff').textContent(),/173 proposed tensor pairs/);
 await page.locator('.ordered-node').nth(2).focus();await page.keyboard.press('Enter');assert.equal(await page.locator('.ordered-node[aria-pressed=true]').count(),2);
 assert(await page.getByRole('button',{name:/Use public files/}).isVisible());
 await page.goto(tensorSharedURL);await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});
 const sharedURL=page.url();assert(sharedURL.includes('&compare='));await page.goto(sharedURL);await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});
 if(out)await page.screenshot({path:out+'/search-comparison.png',fullPage:true});
 await page.locator('#clearQuery').click();await page.waitForFunction(()=>document.getElementById('queryPanel').hidden);
 const header=Buffer.from(JSON.stringify({'model.layers.0.self_attn.q_proj.weight':{dtype:'F32',shape:[2,3],data_offsets:[0,24]}})),prefix=Buffer.alloc(8);prefix.writeBigUInt64LE(BigInt(header.length));
 const privateName='PRIVATE-DO-NOT-UPLOAD.safetensors';await page.locator('#localFiles').setInputFiles({name:privateName,mimeType:'application/octet-stream',buffer:Buffer.concat([prefix,header,Buffer.alloc(24)])});
 await page.waitForFunction(()=>document.getElementById('selectedTitle').textContent==='PRIVATE-DO-NOT-UPLOAD.safetensors'&&!document.getElementById('localFiles').disabled,null,{timeout:90000});assert.equal(new URL(page.url()).hash,'');
 assert.match(await page.locator('#queryFacts').textContent(),/1 named tensors/);assert.match(await page.locator('#queryScope').textContent(),/Local input; no model bytes/);
 for(const basis of ['raw','skeleton']){await page.locator('#scoreBasis').selectOption(basis);assert.equal(await page.locator('#modelRows .score').count(),0);assert.match(await page.locator('#modelRows').textContent(),/cannot be assessed/);}await page.locator('#scoreBasis').selectOption('family');
 const profileDownload=page.waitForEvent('download');await page.locator('#exportQuery').click();const local=JSON.parse(await readFile(await(await profileDownload).path()));assert.equal(local.summary.tensor_count,1);assert.equal(local.scope.payload_status,'not_scanned');assert.equal(local.identity.local,true);assert.equal(await page.locator('.relationship-stage[data-stage=local]').count(),1);
 await page.getByRole('button',{name:'Browse models by name',exact:true}).click();
 await page.locator('#modelRows [data-model-action=compare]').first().click();await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'),null,{timeout:90000});assert((await page.locator('#payloadSummary').textContent()).includes('not compared'));
 assert(!requests.some(r=>r.url.includes(privateName)||r.body?.includes(privateName)));assert(!requests.some(r=>r.method!=='GET'));assert(!requests.some(r=>r.url.includes('/api/')));
 await page.setViewportSize({width:390,height:844});await page.evaluate(()=>scrollTo(0,0));assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Mobile page overflow');
 if(out)await page.screenshot({path:out+'/search-mobile.png',fullPage:true});await page.emulateMedia({colorScheme:'dark'});if(out)await page.screenshot({path:out+'/search-dark.png'});
 await page.locator('#clearQuery').click();await page.waitForFunction(()=>document.getElementById('queryPanel').hidden);
 // Invalid model input gives a visible, recoverable error without a network fallback.
 await page.locator('#localFiles').setInputFiles({name:'bad.safetensors',mimeType:'application/octet-stream',buffer:Buffer.from('invalid')});await page.waitForFunction(()=>document.getElementById('status').dataset.error==='true');assert(await page.locator('#localFiles').isEnabled());
 await page.locator('#filter').fill('Qwen/Qwen3.5-0.8B');await page.locator('#modelRows [data-model-action=query]').first().click();await page.waitForFunction(()=>!document.getElementById('queryPanel').hidden&&!document.getElementById('localFiles').disabled,null,{timeout:90000});
 // Search state survives comparison, reload, Back and Forward without losing BOM choices.
 await page.goto(base+'/search/?q=google%2Ftflite-mobilenet-v2-int8&publisher=google&inspection=profile&standard=spdx-2.3&variant=extended');
 await page.locator('#inspectionPanel').waitFor({timeout:90000});
 await page.getByRole('button',{name:'Compare this model',exact:true}).click();
 await page.waitForFunction(()=>!document.getElementById('localFiles').disabled&&!document.getElementById('queryPanel').hidden);
 await page.locator('#scoreBasis').selectOption('skeleton');
 await page.locator('#filter').fill('efficientnet');await page.locator('#publisher').selectOption('google');await page.locator('#sort').selectOption('name');
 assert.equal(new URL(page.url()).searchParams.get('standard'),'spdx-2.3');assert.equal(new URL(page.url()).searchParams.get('variant'),'extended');
 await page.reload();await page.waitForFunction(()=>!document.getElementById('localFiles').disabled&&!document.getElementById('queryPanel').hidden);
 assert.equal(await page.locator('#filter').inputValue(),'efficientnet');assert.equal(await page.locator('#publisher').inputValue(),'google');assert.equal(await page.locator('#sort').inputValue(),'name');
 await page.locator('#modelRows [data-model-action=compare]').first().click();await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'));
 await page.goBack();await page.waitForFunction(()=>document.getElementById('comparisonPanel').hidden&&!document.getElementById('localFiles').disabled);
 await page.goForward();await page.waitForFunction(()=>document.getElementById('status').textContent.includes('Comparison ready. Review structure changes'));
 await page.locator('#modelRows [data-model-action=evidence]').first().click();await page.locator('#inspectionPanel').waitFor();
 await page.locator('#filter').fill('zz-no-model');assert(await page.locator('#inspectionPanel').isHidden());
 assert.deepEqual(errors,[]);
 const nojs=await browser.newContext({javaScriptEnabled:false});const staticPage=await nojs.newPage();await staticPage.goto(base+'/search/');assert(await staticPage.locator('#method').isVisible());assert(await staticPage.locator('noscript a').first().isVisible());await nojs.close();
 console.log(JSON.stringify({status:'passed',base,publicQuery:true,filters:true,sharedComparison:true,modules:true,allRowsDownload:true,localSafeTensors:true,noUpload:true,noPrivateNamesInURLs:true,unknownHashes:true,mobile:true,dark:true,noJavaScriptMethod:true,inputErrorRecovery:true,pageErrors:errors}));
}catch(error){if(out)await page.screenshot({path:out+'/failure.png',fullPage:true});console.error(JSON.stringify({overflow:await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,elements:[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>innerWidth+1).slice(0,24).map(e=>({tag:e.tagName,id:e.id,class:String(e.className),right:e.getBoundingClientRect().right}))})),statusText:await page.locator('#status').textContent(),pageErrors:errors,recentRequests:requests.slice(-8).map(r=>r.url)}));throw error;}finally{await browser.close();if(server)await new Promise(r=>server.close(r));}
