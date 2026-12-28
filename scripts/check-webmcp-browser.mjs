import assert from 'node:assert/strict';
import {mkdir,writeFile,readFile} from 'node:fs/promises';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const out=process.env.DEEPBOM_REVIEW_OUTPUT||'.local-validation/webmcp';await mkdir(out,{recursive:true});
const built=process.argv.includes('--dist');
const source=!built&&!process.env.LIVE_URL;
const server=createStaticTestServer(built?'dist':process.cwd(),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.LIVE_URL||`http://127.0.0.1:${server.address().port}`;
const browser=await chromium.launch({args:['--no-sandbox','--enable-experimental-web-platform-features']});
const context=await browser.newContext({serviceWorkers:'block',viewport:{width:1280,height:900},extraHTTPHeaders:{'x-deepbom-usage-test':'1'}});
const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
if(source)await page.route('**/search/**',async route=>{const url=new URL(route.request().url());const file='web'+url.pathname+(url.pathname.endsWith('/')?'index.html':'');try{const body=await readFile(file);await route.fulfill({body,contentType:file.endsWith('.html')?'text/html':file.endsWith('.js')?'text/javascript':file.endsWith('.json')?'application/json':file.endsWith('.css')?'text/css':'application/octet-stream'});}catch{await route.continue();}});
const tools=()=>page.evaluate(async()=>{const m=document.modelContext||navigator.modelContext;return (await m.getTools()).map(t=>t.name);});
const call=(name,input={})=>page.evaluate(async({name,input})=>{const m=document.modelContext||navigator.modelContext;const t=(await m.getTools()).find(t=>t.name===name);if(!t)throw Error('Tool missing: '+name);const value=await m.executeTool(t,JSON.stringify(input));return typeof value==='string'?JSON.parse(value):value;},{name,input});
try{
 await page.goto(base+(source?'/web/':'/'));
 assert.deepEqual(await tools(),[]);
 await page.locator('#webMcpControls > summary').click();await page.locator('#webMcpEnabled').check();
 await page.waitForFunction(()=>document.getElementById('webMcpStatus').textContent.includes('are ready'));
 assert.equal((await tools()).length,3);
 console.log('native state',await call('deepbom_workspace_state'));
 await assert.rejects(()=>call('deepbom_read_evidence',{section:'summary'}));
 await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');
 await page.waitForFunction(()=>document.body.dataset.entryPhase==='ready');
 assert.equal((await call('deepbom_analyze_selected')).status,'started');
 await page.waitForFunction(()=>document.body.dataset.entryPhase==='complete',null,{timeout:90000});
 const summary=await call('deepbom_read_evidence',{section:'summary'});
 assert.equal(summary.evidence.schema,'deepbom.review_summary.v1');assert.match(summary.artifact.sha256,/^[a-f0-9]{64}$/);
 const rows=await call('deepbom_read_evidence',{section:'model_summary',limit:1});assert.equal(rows.evidence.rows.length,1);
 assert.equal(rows.artifact.sha256,summary.artifact.sha256);
 await page.locator('#fileInput').setInputFiles([{name:'broken.onnx',mimeType:'application/octet-stream',buffer:Buffer.from('broken')}]);
 await page.waitForFunction(()=>document.body.dataset.entryPhase!=='complete');
 await assert.rejects(()=>call('deepbom_read_evidence',{section:'summary'}));
 // Existing paired-file entry, automatic procedures and embedded comparison adapter.
 await page.locator('#fileInput').setInputFiles(['skills/deepbom-model-evidence/examples/fp32.onnx','skills/deepbom-model-evidence/examples/int8.onnx']);
 await page.waitForFunction(()=>document.getElementById('artifactEntry').dataset.pair==='true');
 await call('deepbom_analyze_selected');
 await page.waitForFunction(()=>document.querySelector('#comparisonWorkspace iframe')?.contentDocument?.getElementById('lineageResult')?.hidden===false,null,{timeout:90000});
 const pair=await call('deepbom_read_evidence',{section:'comparison'});
 assert.equal(pair.schema,'deepbom.lineage_chat_summary.v1');assert(pair.procedures.length>=3);
 const incomplete=pair.procedures.find(p=>p.method==='symmetric_int8_range');
 assert.equal(incomplete.outcome,'incomplete');assert(incomplete.tensor_reasons.some(r=>r.reason==='reference_range_scale_does_not_round_to_serialized_scale'));
 assert(pair.tensor_reasons);console.log('paired procedures',pair.procedures.map(p=>({method:p.method,outcome:p.outcome})));
 // Changing the procedure inside the embedded workspace invalidates its result.
 await page.frameLocator('#comparisonWorkspace iframe').locator('#lineageMethod').selectOption('nearest_even_fp32');
 assert.equal((await call('deepbom_workspace_state')).phase,'ready');
 assert.equal((await call('deepbom_analyze_selected')).status,'started');
 await page.waitForFunction(()=>document.querySelector('#comparisonWorkspace iframe')?.contentDocument?.getElementById('lineageResult')?.hidden===false,null,{timeout:90000});
 const updated=await call('deepbom_read_evidence',{section:'comparison'});assert.equal(updated.method,'nearest_even_fp32');assert.equal(updated.procedures.length,1);
 await page.locator('#webMcpEnabled').uncheck();assert.deepEqual(await tools(),[]);
 for(const width of [390,1280])for(const theme of ['light','dark']){await page.setViewportSize({width,height:900});await page.evaluate(theme=>document.documentElement.dataset.theme=theme,theme);await page.waitForTimeout(100);assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));}
 // Chromium 149 also reports deliberately rejected tool calls as page errors.
 assert.deepEqual(errors,['Complete the selected analysis before reading its evidence.','Complete the selected analysis before reading its evidence.']);
 await writeFile(out+'/browser.json',JSON.stringify({browser:browser.version(),nativeWebMcp:true,singleArtifact:summary.artifact.sha256,procedures:pair.procedures,revoked:true,expectedToolRejections:errors.length,unexpectedPageErrors:0},null,2));
 await page.locator('#webMcpEnabled').check();await page.waitForFunction(()=>document.getElementById('webMcpStatus').textContent.includes('are ready'));
 await page.evaluate(()=>window.dispatchEvent(new PageTransitionEvent('pagehide',{persisted:true})));assert.deepEqual(await tools(),[]);assert(!await page.locator('#webMcpEnabled').isChecked());
 const fallbackBrowser=await chromium.launch({args:['--no-sandbox']});
 try {
  const fallback=await fallbackBrowser.newPage({serviceWorkers:'block'});
  await fallback.goto(base+(source?'/web/':'/'));
  await fallback.locator('#webMcpControls > summary').click();await fallback.locator('#webMcpEnabled').check();
  await fallback.waitForFunction(()=>document.getElementById('webMcpEnabled').disabled);
  assert.match(await fallback.locator('#webMcpStatus').textContent(),/unavailable in this browser/);
  assert.equal(await fallback.locator('#artifactEntry').getAttribute('data-phase'),'empty');
 } finally { await fallbackBrowser.close(); }
 console.log('Native WebMCP browser check passed: opt-in, real ONNX analysis, invalidated evidence, embedded pair, reason preservation and revocation.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
