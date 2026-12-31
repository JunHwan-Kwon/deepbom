import assert from 'node:assert/strict';
import {readFile,mkdtemp,rm,stat} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import http from 'node:http';
import {gunzipSync} from 'node:zlib';
import {chromium} from 'playwright';
import {buildModelPages,modelPageRecords,renderModelPage,safeLink} from './build-model-pages.mjs';
import {graphInsights,inspectionSummary,publishedInspections} from './model-page-evidence.mjs';
import {compositionSegments} from '../web/lib/model-presentation.js';
import {modelPresentation,modelPagePath} from '../web/lib/model-presentation.js';

const root=process.cwd(),dist=await mkdtemp(path.join(tmpdir(),'deepbom-model-pages-'));
const discovery=JSON.parse(await readFile('web/data/discovery.json','utf8')),catalog=JSON.parse(await readFile('web/search/data/catalog.json','utf8'));
const index=JSON.parse(gunzipSync(await readFile('web/search/data/'+catalog.index.file))),rows=await modelPageRecords(root,discovery,index);
let browser,server;
try{
 const pages=await buildModelPages({root,dist}),urls=new Set(pages.map(p=>p.url));
 assert.equal(urls.size,rows.length+1);const publication=JSON.parse(await readFile('config/library-bom-publication.v1.json'));assert(pages.every(p=>p.lastmod===[discovery.search_snapshot.slice(0,10),publication.timestamp.slice(0,10)].sort().at(-1)),'Catalog pages retain the latest recorded snapshot or BOM publication date');
 assert.equal(modelPagePath('Publisher/Model.INT8'),'/models/publisher/model.int8/');
 for(const name of ['../model','a/../b','a/b/c','a/<script>','a/b?x'])assert.throws(()=>modelPagePath(name));
 for(const url of ['javascript:alert(1)','data:text/html,hi','//evil.test','/\\evil.test','https://user@evil.test','/a\nb'])assert.equal(safeLink(url),null,url);
 assert.equal(safeLink('https://huggingface.co/a/b'),'https://huggingface.co/a/b');
 for(const row of rows){
  const html=await readFile(path.join(dist,row.href,'index.html'),'utf8'),view=modelPresentation(row);
  assert(html.includes('https://deepbom.org'+row.href),'Self canonical');
  const metadata=JSON.parse(html.match(/<script type="application\/ld\+json">(.*?)<\/script>/s)[1]);
  assert.equal(metadata['@graph'][0].url,'https://deepbom.org'+row.href);
  assert.equal(metadata['@graph'][0]['@type'],'WebPage');
  assert(html.includes('name="twitter:card"'));

  assert.equal(html.includes('noindex,follow'),!view.indexable);
  assert.equal(pages.find(p=>p.url===row.href).indexable,view.indexable);
  assert.equal((html.match(/<h1>/g)||[]).length,1);
  assert([...html.matchAll(/href="(\/models\/[^"]+)"/g)].some(m=>m[1]!==row.href),'Every model has another model entry point');
  if(row.facts?.tensor_count==null)assert(html.includes('Metadata only'));
  assert(html.includes(row.revision),'Revision retained');
  assert(!/undefined|NaN|�/.test(html),'No invalid rendered fields');
  if(row.selected_files)assert.equal(row.selected_files.length,row.facts.file_count,'Selected scope '+row.title);
  assert.equal(html.includes('Download CycloneDX BOM'),!!row.bom,'BOM action reflects availability');
  const description=html.match(/<meta name="description" content="([^"]*)"/)[1];
  if(view.indexable){assert(description.includes('. Includes '),'Complete descriptive sentence');assert(!/\. (file scope|recorded output|[0-9]+ recorded)/.test(description),'No sentence fragments');}
  if(view.indexable)assert.equal(description.includes('downloadable CycloneDX BOM'),!!row.bom,'No unavailable BOM promises');
  if(view.total)assert(Math.abs(compositionSegments(view).reduce((s,p)=>s+p.percent,0)-100)<1e-8);
  if(row.artifact_sha256===row.revision){assert(html.includes('Artifact SHA-256 / source identifier:'));assert(!html.includes('Recorded revision / source identifier:'));}
  if(row.insights?.ranges.length)assert(html.includes('representable output ranges'));
  if(!row.inspection)assert(html.includes('Missing results are not zero findings'));
  if(view.graph)assert(html.includes('Task not recorded')||/Declared:|Inferred:/.test(html),'Neighbor task status');
  if(view.graph)assert(html.includes('Operator composition'));else assert(!html.includes('Operator composition'));
  const ld=JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)[1]);assert.equal(ld['@graph'].find(row=>row['@type']==='BreadcrumbList').itemListElement.at(-1).item,'https://deepbom.org'+row.href);
  for(const [,href]of html.matchAll(/href="(\/models\/[^"]*)"/g))assert(urls.has(href),'Internal model link '+href);
 }
 const sample=rows.find(r=>r.title==='google/tflite-mobilenet-v2-int8');
 const conv=sample.insights.ranges.find(g=>g.op==='CONV_2D'),depthwise=sample.insights.ranges.find(g=>g.op==='DEPTHWISE_CONV_2D');
 assert.deepEqual(conv.counts,{zero:18,signed:18,other:0,missing:0});
 assert.equal(depthwise.counts.zero,17);assert.equal(depthwise.ranges.length,17);
 assert(sample.inspection.counts.high>0);assert.equal(sample.inspection.counts.defects,0);
 const published=await publishedInspections(root);
 assert.equal(inspectionSummary(published,{...sample,artifact_sha256:'0'.repeat(64)}),null,'No findings transferred by model name alone');
 assert.throws(()=>inspectionSummary(published,{...sample,format:'onnx'}),/scope mismatch/);
 assert.equal(graphInsights(null),null,'Weight inventories have no graph-range claims');
 const unsafeBom=renderModelPage({...sample,bom:'javascript:alert(1)'}).html;
 assert(!unsafeBom.includes('downloadable CycloneDX BOM'));
 const hostile=structuredClone(sample);hostile.facts.operators=[['<img src=x onerror=alert(1)>',1]];
 assert(!renderModelPage(hostile).html.includes('<img src=x'));
 const empty={...sample,facts:{tensor_count:null,operator_count:null,bytes:null}};
 assert.equal(modelPresentation(empty).indexable,false);assert(renderModelPage(empty).html.includes('Not recorded'));
 // Serve generated pages and actual shared styles; no model downloads.
 server=http.createServer(async(req,res)=>{
  try{
   const url=new URL(req.url,'http://localhost'),name=decodeURIComponent(url.pathname);
   const base=name.startsWith('/models/')?dist:name.startsWith('/evaluate/')?path.join(root,'web'):root;
   let file=path.resolve(base,'.'+name);if(!file.startsWith(base+path.sep))throw Error('Invalid path');
   if((await stat(file)).isDirectory())file=path.join(file,'index.html');
   const data=await readFile(file),ext=path.extname(file);res.setHeader('Content-Type',({'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json'})[ext]||'application/octet-stream');res.end(data);
  }catch{res.statusCode=404;res.end('Not found');}
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));const origin='http://127.0.0.1:'+server.address().port;
 browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const staticContext=await browser.newContext({javaScriptEnabled:false,viewport:{width:320,height:800}}),page=await staticContext.newPage();
 for(const row of [sample,rows.find(r=>r.format==='gguf'),rows.find(r=>r.facts.file_count>1),rows.find(r=>!modelPresentation(r).indexable)]){
  await page.goto(origin+row.href);assert.equal(await page.locator('h1').textContent(),row.title+(row.variant?' '+row.variant:''));
  assert.equal(await page.locator('.model-facts').count(),1);
  if(row.selected_files?.length){await page.getByText(row.selected_files.length+' selected '+(row.selected_files.length===1?'file':'files'),{exact:true}).click();await page.locator('details code').filter({hasText:row.selected_files[0]}).first().waitFor({state:'visible'});}
  const overflow=await page.evaluate(()=>[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.width&&r.right>innerWidth+1;}).slice(0,12).map(e=>({tag:e.tagName,class:e.className,text:e.textContent.slice(0,100),right:e.getBoundingClientRect().right})));
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Mobile overflow '+row.title+' '+JSON.stringify(overflow));
 }
 await page.goto(origin+sample.href);
 assert.equal(await page.locator('.entry-operator-glyph [data-op-family]').count(),modelPresentation(sample).parts.length);
 const widths=await page.locator('.entry-operator-glyph span').evaluateAll(nodes=>nodes.map(n=>n.getBoundingClientRect().width));
 assert(widths[0]>widths.at(-1),'Bar widths encode operator counts');
 assert.match(await page.locator('.model-neighbors').textContent(),/Declared: image-segmentation/);
 assert.match(await page.locator('.model-review-headline').textContent(),/high-priority findings.*0 artifact defects/);
 const quantization=page.locator('.model-range-summary details').first();
 assert.equal(await quantization.getAttribute('open'),null);await quantization.locator('summary').click();
 assert(await quantization.locator('ul').isVisible(),'Ranges expand without JavaScript');
 await page.goto(origin+'/models/');assert.equal(await page.locator('tbody tr').count(),rows.length);
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Directory overflow');
 await staticContext.close();
 // Delayed enhancement keeps the first mobile frame compact; failure restores links.
 const delayed=await browser.newContext({viewport:{width:390,height:844}}),slow=await delayed.newPage();
 let releaseMenu;const menuGate=new Promise(r=>releaseMenu=r);
 await delayed.route('**/site-navigation.js',async route=>{await menuGate;await route.continue();});
 await slow.goto(origin+sample.href,{waitUntil:'domcontentloaded'});
 assert.equal(await slow.locator('html').getAttribute('data-navigation-pending'),'true');
 const initialHeight=await slow.locator('.brief-header').evaluate(e=>e.getBoundingClientRect().height);
 assert(initialHeight<115,'Compact before menu initialization');releaseMenu();
 await slow.locator('.site-menu-toggle').waitFor();
 assert.equal(await slow.locator('.brief-header').evaluate(e=>e.getBoundingClientRect().height),initialHeight,'No menu-induced layout shift');
 await delayed.close();
 const failed=await browser.newContext({viewport:{width:390,height:844}}),fallback=await failed.newPage();
 await failed.route('**/site-navigation.js',route=>route.abort());await fallback.goto(origin+sample.href);
 await fallback.waitForFunction(()=>!document.documentElement.dataset.navigationPending);
 assert(await fallback.locator('nav[aria-label="Main navigation"]').isVisible(),'Menu failure retains navigation');
 assert.deepEqual(await fallback.locator('nav[aria-label="Main navigation"] a').allTextContents(),['Compare','Lineage','Receipts','Library','Docs','For reviewers']);await failed.close();
 const context=await browser.newContext(),themed=await context.newPage(),errors=[];
 themed.on('pageerror',err=>errors.push(err.message));
 for(const width of [320,1440]){
  await themed.setViewportSize({width,height:900});await themed.goto(origin+sample.href);
  const before=await themed.locator('html').getAttribute('data-theme');await themed.locator('#themeToggle').click();
  assert.notEqual(await themed.locator('html').getAttribute('data-theme'),before);
  assert(await themed.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Themed overflow');
 }
 await themed.setViewportSize({width:390,height:850});await themed.goto(origin+sample.href);
 await themed.screenshot({path:'.local-validation/model-pages/model-mobile.png',fullPage:true});
 await themed.setViewportSize({width:1440,height:1000});
 await themed.screenshot({path:'.local-validation/model-pages/model-desktop.png',fullPage:true});
 assert.deepEqual(errors,[]);
 console.log('Model pages: source scope, shared facts, canonical URLs, metadata-only exclusion, safe HTML/links, no-JavaScript navigation, mobile and theme checks passed.');
}finally{
 await browser?.close();if(server)await new Promise(resolve=>server.close(resolve));await rm(dist,{recursive:true,force:true});
}
