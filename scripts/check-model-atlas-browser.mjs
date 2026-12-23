import assert from 'node:assert/strict';
import {readFile,mkdir} from 'node:fs/promises';
import {resolve} from 'node:path';
import {chromium,webkit} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const catalog=JSON.parse(await readFile('web/search/data/catalog.json'));
const out=process.env.DEEPBOM_ATLAS_OUTPUT_DIR;if(out)await mkdir(out,{recursive:true});
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.LIVE_URL||'http://127.0.0.1:'+server.address().port;
const engine=process.env.DEEPBOM_ATLAS_BROWSER==='webkit'?webkit:chromium;
const browser=await engine.launch({headless:true,...(engine===chromium?{args:['--no-sandbox']}:{} ),...(process.env.DEEPBOM_ATLAS_EXECUTABLE?{executablePath:process.env.DEEPBOM_ATLAS_EXECUTABLE}:{})});
const context=await browser.newContext({viewport:{width:1440,height:1000},serviceWorkers:'block',reducedMotion:'reduce',extraHTTPHeaders:{'x-deepbom-usage-test':'1'}}),page=await context.newPage(),errors=[],requests=[];
await context.route('**/*',route=>new URL(route.request().url()).origin===base?route.continue():route.abort());
page.on('pageerror',e=>errors.push(e.message));context.on('request',r=>requests.push({url:r.url(),method:r.method()}));
const loaded=()=>page.waitForFunction(()=>document.querySelector('#modelAtlas')?.getAttribute('aria-busy')==='false');
const noOverflow=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
const shot=async name=>{if(out)await page.locator('#atlasSection').screenshot({path:out+'/'+name+'.png'});};
try{
 // Home hosts the same atlas without loading the analyzer or model weights.
 await context.route('**/search/data/catalog.json',route=>route.fulfill({status:503,body:'Unavailable'}),{times:1});
 await page.goto(base+'/');await page.locator('#atlasSection').scrollIntoViewIfNeeded();
 await page.getByRole('button',{name:'Retry model map',exact:true}).click();
 await page.waitForSelector('.atlas-node',{timeout:90000});
 await loaded();assert.match(await page.locator('.atlas-panel h3').textContent(),/tflite-mobilenet-v2/);assert(await page.locator('.atlas-orbit .atlas-edge').count()>0);
 assert.equal(await page.locator('.atlas-toolbar input').isVisible(),false,'Home uses one search input');
 assert.match(await page.locator('.project-author').textContent(),/Jun-Hwan Kwon, Ph.D.[\s\S]*Yonsei University/);
 assert.equal(await page.locator('.project-author').evaluate(n=>Boolean(n.closest('details'))),false);
 await shot('home-map');
 await page.locator('#modelNameSearch').fill('google/tflite-mobilenet');
 await page.waitForFunction(()=>document.querySelectorAll('#homeSearchResults article').length===1);
 assert.equal(await page.locator('.atlas-node[role=button]').count(),1);
 await page.getByRole('button',{name:'Show on map',exact:true}).click();await loaded();
 const homeId=await page.locator('#modelAtlas').getAttribute('data-selected-model'),homeURL=page.url();
 assert(homeURL.includes('#atlas='));assert(await page.locator('.atlas-edge').count()>0);
 await page.locator('.atlas-node[role=button]:not([data-selected=true]) .atlas-label').first().click();await loaded();await page.locator('#modelNameSearch').fill('whisper');await page.goBack();await loaded();
 assert.equal(await page.locator('#modelAtlas').getAttribute('data-selected-model'),homeId,'History restores the selected model even when its query changes');
 await page.getByRole('button',{name:'Inside model',exact:true}).click();
 assert(await page.locator('.atlas-component').count()>0);
 await page.locator('#modelNameSearch').fill('smolvla');
 await page.waitForFunction(()=>document.querySelector('#homeSearchResults')?.textContent.includes('lerobot/smolvla'));
 assert.equal(await page.locator('.atlas-component').count(),0,'New home query leaves the previous internal view');
 await page.getByRole('button',{name:'Show on map',exact:true}).click();await loaded();
 assert.match(await page.locator('.atlas-panel').textContent(),/SmolVLM2-500M-Video-Instruct/);
 assert(!requests.some(r=>new URL(r.url).pathname==='/web/app.js'),'Map browsing never starts a local analysis');
 await page.goto(homeURL);await loaded();
 assert.equal(await page.locator('#modelAtlas').getAttribute('data-selected-model'),homeId);
 assert.match(await page.locator('.atlas-panel').textContent(),/image-classification.*inferred from recorded/);
 const homePeer=await page.locator('.atlas-related[data-peer-id]').first().getAttribute('data-peer-id');
 await page.locator('.atlas-related[data-peer-id]').first().click();
 await page.waitForFunction(()=>document.querySelector('#comparisonPanel')?.hidden===false&&!document.querySelector('#localFiles').disabled,null,{timeout:90000});
 assert(page.url().includes(encodeURIComponent(homePeer)));assert.equal(await page.locator('#scoreBasis').inputValue(),'skeleton');
 await page.goBack();await loaded();assert.equal(await page.locator('#modelAtlas').getAttribute('data-selected-model'),homeId);
 for(const width of [320,390,1440]){
  await page.setViewportSize({width,height:1000});
  for(const theme of ['light','dark']){await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);await noOverflow();await shot('home-'+theme+'-'+width);}
 }
 await page.setViewportSize({width:1440,height:1000});
 await page.evaluate(()=>document.documentElement.dataset.theme='light');
 await page.goto(base+'/search/#catalog');await page.waitForSelector('.atlas-node',{timeout:90000});
 assert.equal(await page.locator('.atlas-node').count(),catalog.scope.indexed_models);
 assert.equal(await page.locator('.atlas-edge').count(),0,'No fabricated all-to-all ancestry');
 assert.equal(await page.locator('.atlas-node-label').count(),catalog.scope.indexed_models,'Every model has a visible outer name');
 assert.equal(await page.locator('.atlas-center').count(),0,'No central plaque covers model connections');
 assert(await page.evaluate(()=>{const frame=document.querySelector('.atlas-svg:not(.atlas-orbit)').getBoundingClientRect(),labels=[...document.querySelectorAll('.atlas-node-label')].map(n=>n.getBoundingClientRect());return labels.every(r=>r.left>=frame.left&&r.right<=frame.right&&r.top>=frame.top&&r.bottom<=frame.bottom)&&labels.every((r,i)=>labels.slice(i+1).every(b=>r.right<=b.left||b.right<=r.left||r.bottom<=b.top||b.bottom<=r.top));}),'Names fit the canvas without overlapping');
 await shot('atlas-overview');
 await page.getByRole('searchbox',{name:'Find a model in the atlas'}).fill('U-2-Netp');
 await page.locator('.atlas-node[role=button] .atlas-label').click();await loaded();
 assert.match(await page.locator('.atlas-panel h3').textContent(),/U-2-Netp/);await shot('atlas-unet-connections');
 await page.getByRole('button',{name:'Explore internal structure',exact:true}).click();
 assert.equal(await page.locator('.atlas-component-list button').count(),8);
 assert.match(await page.locator('.atlas-component-list button').first().textContent(),/Conv[\s\S]*kernel/);
 assert(await page.locator('.atlas-svg:not(.atlas-orbit)').isHidden());
 await shot('atlas-unet-inside');
 await page.getByRole('button',{name:'Models',exact:true}).click();

 const filter=page.getByRole('searchbox',{name:'Find a model in the atlas'});
 await filter.fill('zz-nonexistent');assert.equal(await page.locator('.atlas-node[role=button]').count(),0);assert.match(await page.locator('.atlas-status').textContent(),/0 models visible/);
 await filter.fill('Qwen 0.8B');assert(await page.locator('.atlas-node[role=button]').count()>0);
 await filter.fill('');const first=page.locator('.atlas-node[tabindex="0"]').first();await first.focus();await page.keyboard.press('ArrowRight');
 const keyboardId=await page.evaluate(()=>document.activeElement.getAttribute('data-model-id'));assert(keyboardId);await page.keyboard.press('Enter');await loaded();assert.equal(await page.locator('#modelAtlas').getAttribute('data-selected-model'),keyboardId);
 // Known graph query; the URL restores atlas selection independently of comparisons.
 await page.goto(base+'/search/#catalog');await page.waitForSelector('.atlas-example-list');await page.locator('.atlas-example-list button').first().click();await loaded();
 const graphId=await page.locator('#modelAtlas').getAttribute('data-selected-model'),sharedURL=page.url();assert(sharedURL.includes('#atlas='));
 assert(await page.locator('.atlas-edge[data-kind=structure]').count()>0);await shot('atlas-graph');
 await page.emulateMedia({reducedMotion:'no-preference'});await page.locator('.atlas-orbit .atlas-node').first().focus();await page.keyboard.press('ArrowRight');const focusedId=await page.evaluate(()=>document.activeElement.dataset.orbitId);await page.getByRole('button',{name:'Rotate ↷',exact:true}).evaluate(n=>n.click());await page.waitForTimeout(400);assert.equal(await page.evaluate(()=>document.activeElement.dataset.orbitId),focusedId);await page.emulateMedia({reducedMotion:'reduce'});
 const before=await page.locator('.atlas-orbit [data-layer=architecture]').first().getAttribute('transform');await page.getByRole('button',{name:'Rotate ↷',exact:true}).click();assert.notEqual(await page.locator('.atlas-orbit [data-layer=architecture]').first().getAttribute('transform'),before);
 assert(await page.locator('.atlas-edge[data-kind=structure]').evaluateAll(edges=>edges.every(e=>Number(e.dataset.score)/100===Number(e.style.getPropertyValue('--strength'))&&getComputedStyle(e).stroke!=='none')));
 const peer=page.locator('.atlas-related[data-peer-id]').first(),peerId=await peer.getAttribute('data-peer-id'),score=Number(await peer.getAttribute('data-score'));
 await page.getByRole('button',{name:'Explore internal structure',exact:true}).click();assert.equal(await page.locator('.atlas-component-list button').count(),8);
 const firstComponent=await page.locator('.atlas-component').first().getAttribute('data-component-id');
 await page.getByRole('button',{name:'Next groups',exact:true}).click();assert.notEqual(await page.locator('.atlas-component').first().getAttribute('data-component-id'),firstComponent);
 await page.getByRole('button',{name:'Previous groups',exact:true}).click();await page.locator('.atlas-board details').filter({has:page.locator('.atlas-component-list')}).evaluate(n=>n.open=true);await page.locator('.atlas-component-list button').first().click();await page.waitForSelector('.atlas-shared button');
 assert.match(await page.locator('.atlas-shared').textContent(),/occurrences/);await shot('atlas-shared');
 await page.getByRole('button',{name:'Models',exact:true}).click();await page.locator('.atlas-related[data-peer-id]').first().click();
 await page.waitForFunction(()=>document.querySelector('#comparisonPanel')?.hidden===false&&!document.querySelector('#localFiles').disabled,{timeout:90000});
 assert.equal(await page.locator('#scoreBasis').inputValue(),'skeleton');
 assert.match(await page.locator('#comparisonStats').textContent(),new RegExp(score.toFixed(2).replace('.','\\.')));
 assert(page.url().includes(encodeURIComponent(peerId)));assert(page.url().includes('metric=skeleton'));
 const compareURL=page.url();await page.reload();await page.waitForFunction(()=>document.querySelector('#comparisonPanel')?.hidden===false&&!document.querySelector('#localFiles').disabled,{timeout:90000});assert.equal(await page.locator('#scoreBasis').inputValue(),'skeleton');
 assert.match(await page.locator('#comparisonStats').textContent(),new RegExp(score.toFixed(2).replace('.','\\.')));
 await page.goto(sharedURL);await page.waitForSelector('#modelAtlas[data-selected-model]');await loaded();assert.equal(await page.locator('#modelAtlas').getAttribute('data-selected-model'),graphId);
 // Tensor inventories retain their own source namespaces; graph edges are not invented.
 await page.goto(base+'/search/#catalog');await page.waitForSelector('.atlas-example-list');await page.locator('.atlas-example-list button').nth(1).click();await loaded();
 await page.getByRole('button',{name:'Inside model',exact:true}).click();assert.match(await page.locator('.atlas-panel').textContent(),/Named tensor groups/);
 assert.match(await page.locator('.atlas-board').textContent(),/language_model\.layers[\s\S]*BF16[\s\S]*stored values/);await page.locator('.atlas-board details').filter({has:page.locator('.atlas-component-list')}).evaluate(n=>n.open=true);await page.locator('.atlas-component-list button').first().click();await page.waitForSelector('.atlas-shared button');
 assert.match(await page.locator('.atlas-shared').textContent(),/records/);await shot('atlas-tensor-parts');
 // Theme contrast, narrow layout and actual touch-sized equivalent controls.
 for(const width of [320,390,768,1440]){
  await page.setViewportSize({width,height:900});
  for(const theme of ['light','dark']){await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);await noOverflow();
   if(width===390||width===1440)await shot('atlas-'+theme+'-'+width);}
 }
 // A failed profile load offers retry without altering the comparison query.
 await page.setViewportSize({width:1440,height:1000});await page.goto(base+'/search/#catalog');await page.reload();await page.waitForSelector('.atlas-example-list');
 let failOnce=true;const failingProfile='**/search/data/profiles/google--tflite-mobilenet*.json.gz';
 const failProfile=route=>{if(failOnce){failOnce=false;return route.fulfill({status:503,body:'temporarily unavailable'});}return route.continue();};
 await context.route(failingProfile,failProfile);await page.locator('.atlas-example-list button').first().click();
 await page.getByRole('button',{name:'Retry model',exact:true}).waitFor();assert.equal(await page.locator('#queryPanel').isVisible(),false);
 await page.getByRole('button',{name:'Retry model',exact:true}).click();await loaded();assert(await page.getByRole('button',{name:'Explore internal structure',exact:true}).isVisible());
 await context.unroute(failingProfile,failProfile);
 // Fast selection uses the latest model response. The worker query state is separate.
 await page.goto(base+'/search/#catalog');await page.waitForSelector('.atlas-example-list');
 await page.evaluate(()=>{const buttons=document.querySelectorAll('.atlas-example-list button');buttons[0].click();document.querySelectorAll('.atlas-node[role=button]')[0].dispatchEvent(new MouseEvent('click',{bubbles:true}));});await loaded();
 assert.equal(await page.locator('.atlas-node[data-selected=true]').count(),1);
 assert.equal(await page.locator('#queryPanel').isVisible(),false);
 await page.goto(base+'/search/#catalog');await page.waitForSelector('.atlas-example-list');
 await page.getByRole('searchbox',{name:'Find a model in the atlas'}).fill('smolvla');
 await page.locator('.atlas-node[role=button] .atlas-label').click();await loaded();
 assert.match(await page.locator('.atlas-panel').textContent(),/Publisher-declared lineage/);
 assert.match(await page.locator('.atlas-panel').textContent(),/SmolVLM2-500M-Video-Instruct/);
 assert(await page.locator('.atlas-edge[data-kind=declared]').count()>0);
 await page.getByRole('button',{name:'Lineage',exact:true}).click();
 assert.match(await page.locator('.atlas-tree').textContent(),/Declared bases[\s\S]*SmolVLM2[\s\S]*Selected model[\s\S]*smolvla/);
 assert.match(await page.locator('.atlas-tree').textContent(),/Parent file \/ revision unspecified/);
 for(const width of [390,1440]){await page.setViewportSize({width,height:1000});for(const theme of ['light','dark']){await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);await noOverflow();await shot('lineage-'+theme+'-'+width);}}
 await page.locator('.atlas-tree section').first().getByRole('button').first().click();await loaded();
 assert.match(await page.locator('.atlas-tree').textContent(),/Declared derivatives[\s\S]*smolvla/);
 await page.getByRole('button',{name:'Explore internal structure',exact:true}).click();
 assert.match(await page.locator('.atlas-panel').textContent(),/Named tensor groups/);await shot('atlas-vla');
 await page.goto(base+'/search/');await page.reload();await loaded();assert.match(await page.locator('.atlas-panel h3').textContent(),/tflite-mobilenet-v2/);await page.getByRole('button',{name:'All models',exact:true}).click();assert(page.url().endsWith('#catalog'));await page.reload();await page.waitForSelector('.atlas-example-list');assert.equal(await page.locator('#modelAtlas').getAttribute('data-selected-model'),null);
 await page.goto(base+'/search/?mode=compare');assert.equal(await page.locator('#atlasSection').isVisible(),false);
 assert.equal(errors.length,0,errors.join('\n'));
 assert(requests.every(r=>r.method==='GET'),'Atlas is read-only');
 console.log(JSON.stringify({status:'passed',engine:process.env.DEEPBOM_ATLAS_BROWSER||'chromium',models:catalog.scope.indexed_models,viewports:[320,390,768,1440],themes:['light','dark'],checks:['keyboard','filters','graph','tensor','shared parts','declared lineage','score continuity','share/reload','races','compare-mode isolation'],comparison:compareURL.replace(base,'')}));
}finally{await browser.close();await new Promise(r=>server.close(r));}
