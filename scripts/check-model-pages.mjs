import assert from 'node:assert/strict';
import {readFile,mkdtemp,rm,stat} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import http from 'node:http';
import {gunzipSync} from 'node:zlib';
import {chromium} from 'playwright';
import {buildModelPages,modelPageRecords,renderModelPage,safeLink} from './build-model-pages.mjs';
import {modelPresentation,modelPagePath} from '../web/lib/model-presentation.js';

const root=process.cwd(),dist=await mkdtemp(path.join(tmpdir(),'deepbom-model-pages-'));
const discovery=JSON.parse(await readFile('web/data/discovery.json','utf8')),catalog=JSON.parse(await readFile('web/search/data/catalog.json','utf8'));
const index=JSON.parse(gunzipSync(await readFile('web/search/data/'+catalog.index.file))),rows=await modelPageRecords(root,discovery,index);
let browser,server;
try{
 const pages=await buildModelPages({root,dist}),urls=new Set(pages.map(p=>p.url));
 assert.equal(urls.size,rows.length+1);
 assert.equal(modelPagePath('Publisher/Model.INT8'),'/models/publisher/model.int8/');
 for(const name of ['../model','a/../b','a/b/c','a/<script>','a/b?x'])assert.throws(()=>modelPagePath(name));
 for(const url of ['javascript:alert(1)','data:text/html,hi','//evil.test','/\\evil.test','https://user@evil.test','/a\nb'])assert.equal(safeLink(url),null,url);
 assert.equal(safeLink('https://huggingface.co/a/b'),'https://huggingface.co/a/b');
 for(const row of rows){
  const html=await readFile(path.join(dist,row.href,'index.html'),'utf8'),view=modelPresentation(row);
  assert(html.includes('https://deepbom.org'+row.href),'Self canonical');
  assert.equal(html.includes('noindex,follow'),!view.indexable);
  assert.equal(pages.find(p=>p.url===row.href).indexable,view.indexable);
  assert.equal((html.match(/<h1>/g)||[]).length,1);
  assert(html.includes(row.revision),'Revision retained');
  assert(!/undefined|NaN|�/.test(html),'No invalid rendered fields');
  if(row.selected_files)assert.equal(row.selected_files.length,row.facts.file_count,'Selected scope '+row.title);
  if(row.bom)assert(html.includes('Download CycloneDX BOM'));
  if(view.graph)assert(html.includes('Operator composition'));else assert(!html.includes('Operator composition'));
  const ld=JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)[1]);assert.equal(ld.itemListElement.at(-1).item,'https://deepbom.org'+row.href);
  for(const [,href]of html.matchAll(/href="(\/models\/[^"]*)"/g))assert(urls.has(href),'Internal model link '+href);
 }
 const sample=rows.find(r=>r.title==='google/tflite-mobilenet-v2-int8');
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
  await page.goto(origin+row.href);assert.equal(await page.locator('h1').textContent(),row.title);
  assert.equal(await page.locator('.model-facts').count(),1);
  if(row.selected_files?.length){await page.getByText(row.selected_files.length+' selected '+(row.selected_files.length===1?'file':'files'),{exact:true}).click();await page.getByText(row.selected_files[0],{exact:true}).waitFor({state:'visible'});}
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Mobile overflow '+row.title);
 }
 await page.goto(origin+'/models/');assert.equal(await page.locator('tbody tr').count(),rows.length);
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Directory overflow');
 await staticContext.close();
 const context=await browser.newContext(),themed=await context.newPage(),errors=[];
 themed.on('pageerror',err=>errors.push(err.message));
 for(const width of [320,1440]){
  await themed.setViewportSize({width,height:900});await themed.goto(origin+sample.href);
  const before=await themed.locator('html').getAttribute('data-theme');await themed.locator('#themeToggle').click();
  assert.notEqual(await themed.locator('html').getAttribute('data-theme'),before);
  assert(await themed.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Themed overflow');
 }
 await themed.screenshot({path:'.local-validation/model-pages/model-desktop.png',fullPage:true});
 assert.deepEqual(errors,[]);
 console.log('Model pages: source scope, shared facts, canonical URLs, metadata-only exclusion, safe HTML/links, no-JavaScript navigation, mobile and theme checks passed.');
}finally{
 await browser?.close();if(server)await new Promise(resolve=>server.close(resolve));await rm(dist,{recursive:true,force:true});
}
