import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.DEEPBOM_LIVE_URL||'http://127.0.0.1:'+server.address().port,browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({serviceWorkers:'block',extraHTTPHeaders:{'x-deepbom-usage-test':'1'}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
const url=path=>base+(!process.env.DEEPBOM_LIVE_URL&&/^\/(verify|privacy|terms|support|medical)$/.test(path)?path+'.html':path);
const paths=['/medical','/evaluate/','/evaluate/regulatory/','/evaluate/quality/','/verify','/reports/evidence/','/reports/optimization/','/privacy','/terms','/support','/guides/compare-model-artifacts/example/review.html','/models/','/about/'];
try{
 for(const path of paths){console.log('Checking',path);const raw=await(await page.request.get(url(path))).text();assert.match(raw,/For reviewers/);await page.goto(url(path));await page.locator('header nav[data-collapsible=true]').waitFor({state:'attached'});
  assert(await page.locator('header a[href="/"]').first().isVisible(),path+' home link');assert(await page.locator('header a[href="/evaluate/"]').count(),path+' reviewer link');assert(await page.locator('footer').count(),path+' footer');assert.deepEqual(await page.locator('header nav[aria-label="Main navigation"] a').allTextContents(),['Compare','Lineage','Receipts','Library','Docs','For reviewers'],path+' navigation order');
  for(const theme of ['light','dark']){await page.evaluate(t=>{document.documentElement.dataset.theme=t;localStorage.setItem('deepbom-theme',t);},theme);
   for(const width of [390,1440]){await page.setViewportSize({width,height:900});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),path+' '+theme+' '+width);if(width===1440)assert(await page.locator('.site-menu-toggle').isHidden(),path+' desktop menu');}
  }
 }
 await page.goto(base+'/reports/evidence/');await page.locator('#request-file').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{}')});assert.match(await page.locator('label:has(#request-file) [data-file-name]').textContent(),/invalid.json/);await page.locator('#run').click();await page.waitForFunction(()=>!document.getElementById('run').disabled);assert(!(await page.locator('#status').textContent()).includes('Validating records'));
 await page.locator('label:has(#request-file)').evaluate(label=>{const data=new DataTransfer();for(const name of ['one.json','two.json'])data.items.add(new File(['{}'],name,{type:'application/json'}));label.dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:data}));});assert.match(await page.locator('#status').textContent(),/Choose one file/);assert.equal(await page.locator('#request-file').evaluate(n=>n.files[0].name),'invalid.json');
 await page.locator('label:has(#request-file)').evaluate(label=>{const data=new DataTransfer();data.items.add(new File(['{}'],'dropped.json',{type:'application/json'}));label.dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:data}));});assert.match(await page.locator('label:has(#request-file) [data-file-name]').textContent(),/dropped.json/);
 await page.goto(url('/verify'));const chooser=page.waitForEvent('filechooser');await page.locator('#drop').focus();await page.keyboard.press('Enter');await(await chooser).setFiles({name:'report.md',mimeType:'text/markdown',buffer:Buffer.from('example')});
 for(const path of ['/evaluate/quality/tool-validation-kit.zip','/guides/compare-model-artifacts/example/summary.pdf'])assert.equal((await page.request.get(base+path)).status(),200,path);
 await page.goto(base+'/web/admin.html');assert.match(await page.locator('meta[name=robots]').getAttribute('content'),/noindex/);
 assert.deepEqual(errors,[]);console.log(JSON.stringify({status:'passed',pages:paths.length,viewports:[390,1440],themes:['light','dark'],checks:['shared navigation','no overflow','themed uploads','keyboard report chooser','review downloads','admin noindex']}));
}finally{await browser.close();await new Promise(r=>server.close(r));}
