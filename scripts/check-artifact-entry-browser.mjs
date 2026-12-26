import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {chromium,webkit} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(process.cwd());await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.LIVE_URL||`http://127.0.0.1:${server.address().port}`,out=process.env.DEEPBOM_REVIEW_OUTPUT||'.local-validation/input-workflow';await mkdir(out,{recursive:true});
const browser=await(process.env.BROWSER==='webkit'?webkit:chromium).launch({headless:true,args:process.env.BROWSER==='webkit'?[]:['--no-sandbox'],executablePath:process.env.BROWSER==='webkit'?process.env.WEBKIT_EXECUTABLE:undefined});
const context=await browser.newContext({serviceWorkers:'block',viewport:{width:1366,height:900},extraHTTPHeaders:{'x-deepbom-usage-test':'1'}}),page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
const phase=async value=>page.waitForFunction(v=>document.getElementById('artifactEntry').dataset.phase===v,value);
try{
 if(!process.env.LIVE_URL)await page.route('**/app.js',async route=>{await new Promise(r=>setTimeout(r,700));await route.continue()});
 await page.goto(base+'/web/');await page.evaluate(()=>document.fonts.ready);
 const initial=await page.locator('#entrySearchSubmit').boundingBox();assert(!await page.locator('#runAudit').isVisible());
 await page.screenshot({path:out+'/idle.png'});
 await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');
 if(!process.env.LIVE_URL){await phase('preparing');assert(await page.locator('#runAudit').isDisabled());assert.match(await page.locator('#selectedModelName').textContent(),/mnist-8/);await page.screenshot({path:out+'/preparing.png'});}
 await phase('ready');const ready=await page.locator('#runAudit').boundingBox();
 console.log('primary positions', {initial, ready});
 assert(Math.abs(initial.x+initial.width-ready.x-ready.width)<2,'The primary action keeps its right edge after selection');
 assert(await page.locator('#runAudit').isEnabled());
 assert(await page.locator('#runAudit').evaluate(e=>getComputedStyle(e).backgroundColor!==getComputedStyle(document.getElementById('artifactEntry')).backgroundColor),'Ready action is visually distinct');
 assert.equal(await page.locator('#runAudit').textContent(),'Analyze');assert(await page.locator('.artifact-picker').isVisible());assert(!await page.locator('#workflowConsole').isVisible());assert.equal(await page.locator('#auditProgress').isVisible(),false);
 for(const width of [390,1366]){await page.setViewportSize({width,height:900});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert(await page.locator('#runAudit').isVisible());await page.screenshot({path:out+`/ready-${width}.png`});}
 await page.locator('#themeToggle').click();await page.screenshot({path:out+'/ready-dark.png'});await page.locator('#themeToggle').click();
 // Changing a file uses the native chooser and does not start analysis.
 await page.locator('#changeModelFile').click();await phase('empty');const chooserPromise=page.waitForEvent('filechooser');await page.locator('.artifact-picker').click();const chooser=await chooserPromise;await chooser.setFiles({name:'broken.onnx',mimeType:'application/octet-stream',buffer:Buffer.from('not an ONNX artifact')});await phase('ready');
 await page.locator('#runAudit').click();await phase('unavailable');assert(!await page.locator('#runAudit').isVisible());assert.match(await page.locator('#entryStateLabel').textContent(),/file|model/i);assert(await page.locator('.artifact-picker span').isVisible());assert.equal(await page.locator('#artifactErrorDetails').getAttribute('open'),null);await page.locator('#artifactErrorDetails summary').click();assert.match(await page.locator('#artifactErrorDetails pre').textContent(),/ONNX|protobuf/);assert(!await page.locator('#workflowConsole').isVisible());
 await page.screenshot({path:out+'/error.png'});
 for(const [name,buffer]of [['wrong.gguf',Buffer.from('this is not a model')],['notes.txt',Buffer.from('notes')]]){
  await page.locator('#fileInput').setInputFiles({name,mimeType:'application/octet-stream',buffer});
  await page.waitForFunction(()=>['ready','unavailable'].includes(document.getElementById('artifactEntry').dataset.phase));
  if(await page.getAttribute('#artifactEntry','data-phase')==='ready')await page.locator('#runAudit').click();
  await phase('unavailable');assert.equal(await page.getAttribute('body','data-workflow-state'),'error');
  assert.doesNotMatch(await page.locator('#analysisPlanStatus').textContent(),/Ready to run|Artifact selected/);
  if(name.endsWith('gguf'))assert.match(await page.locator('#entryStateLabel').textContent(),/valid GGUF header/);
 }

 await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');await phase('ready');await page.locator('#runAudit').click();await phase('complete');
 assert.equal(await page.getAttribute('body','data-workflow-state'),'audited');assert(await page.locator('#workflowConsole').isVisible());assert(await page.locator('#changeModelFile').isEnabled());assert(!await page.locator('#fileInput').isDisabled());
 await page.locator('#artifactEntry').scrollIntoViewIfNeeded();await page.screenshot({path:out+'/complete.png'});
 // Public search and an analyzed local file share the entry without resetting either.
 assert(await page.locator('#modelNameSearch').isVisible());
 await page.locator('#modelNameSearch').fill('classification int8');
 await page.locator('#homeSearchResults article').first().waitFor();
 assert.equal(await page.getAttribute('body','data-workflow-state'),'audited');
 assert.match(await page.locator('#selectedModelName').textContent(),/mnist/);
 assert(await page.locator('#entrySearchSubmit').isVisible());assert(!await page.locator('#runAudit').isVisible());
 assert(await page.locator('#homeSearchStatus').isVisible());
 await page.locator('#modelNameSearch').press('Enter');
 assert.equal(await page.getAttribute('#artifactEntry','data-phase'),'complete','Enter searches, without rerunning the local model');
 await page.locator('#modelNameSearch').fill('');
 assert(!await page.locator('#homeSearchResults').isVisible());

 await page.locator('[data-review-summary-action="bom"]').click();await page.locator('#downloadCycloneDxEvidence').waitFor();
 assert(await page.locator('#bomExportVariant').isVisible(),'Summary opens BOM choices directly');
 assert(await page.evaluate(()=>document.querySelector('.product-about').contains(document.querySelector('.start-paths'))),'Resource links stay out of export panels');
 const download=page.waitForEvent('download');await page.locator('#downloadCycloneDxEvidence').click();const exported=await download;
 const {readFile}=await import('node:fs/promises');const bom=JSON.parse(await readFile(await exported.path(),'utf8'));assert.equal(bom.bomFormat,'CycloneDX');assert.equal(bom.specVersion,'1.7');

 // Selecting the same file again must prepare a new run, not silently do nothing.
 await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');await phase('ready');assert(!await page.locator('#workflowConsole').isVisible());
 // Drop follows the same staged path and remains explicit about starting analysis.
 await page.evaluate(async()=>{const data=await(await fetch('/web/samples/mnist-8.onnx')).arrayBuffer(),dt=new DataTransfer();dt.items.add(new File([data],'dropped.onnx'));document.getElementById('dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:dt}));});await phase('ready');await page.waitForFunction(()=>document.getElementById('selectedModelName').textContent==='dropped.onnx');assert(!await page.locator('#workflowConsole').isVisible());
 // A slow first header read must never overwrite a newer selection.
 await page.evaluate(async()=>{
  const bytes=await(await fetch('/web/samples/mnist-8.onnx')).arrayBuffer();
  const original=File.prototype.slice;
  File.prototype.slice=function(...args){const blob=original.apply(this,args);if(this.name==='slow.onnx'){const read=blob.arrayBuffer.bind(blob);blob.arrayBuffer=async()=>{await new Promise(r=>setTimeout(r,350));return read();};}return blob;};
  const drop=name=>{const dt=new DataTransfer();dt.items.add(new File([bytes],name));document.getElementById('dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:dt}));};
  drop('slow.onnx');drop('latest.onnx');await new Promise(r=>setTimeout(r,500));File.prototype.slice=original;
 });
 await phase('ready');assert.equal(await page.locator('#selectedModelName').textContent(),'latest.onnx');
 // Native disclosure and its controls must not compete for the same grid cells.
 const examples=page.locator('.sample-model-control'),summary=examples.locator('summary');
 for(const width of [320,390,820,1366])for(const theme of ['light','dark']){
  await page.setViewportSize({width,height:900});
  await page.evaluate(value=>document.documentElement.dataset.theme=value,theme);
  assert(!await page.locator('#sampleModelSelect').isVisible(),'Closed examples hide their controls');
  await summary.focus();await page.keyboard.press('Enter');
  await page.locator('#sampleModelSelect').selectOption('tflite-efficientdet-lite0-int8');
  assert((await page.locator('#sampleModelFocus').innerText()).includes(await page.locator('#sampleModelSelect option:checked').textContent()),'Full selected model name remains readable below the native select');
  const selectors=['summary','label','#sampleModelSelect','#trySampleModel','#sampleModelFocus'];
  const boxes=await Promise.all(selectors.map(selector=>examples.locator(selector).boundingBox()));
  for(let i=0;i<boxes.length;i++){
   const a=boxes[i];assert(a&&a.width>0&&a.height>0,`Visible example element: ${selectors[i]}`);
   assert(a.x>=0&&a.x+a.width<=width+1,`Example controls fit at ${width}px (${theme})`);
   for(let j=i+1;j<boxes.length;j++){
    const b=boxes[j];assert(b,'Example control has a layout box');
    const overlap=Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x)>1&&Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y)>1;
    assert(!overlap,`Example ${selectors[i]} overlaps ${selectors[j]} at ${width}px (${theme})`);
   }
  }
  assert(boxes[2].height>=44&&boxes[3].height>=44,'Example controls have touch-sized targets');
  const overflow=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,items:[...document.querySelectorAll('body *')].filter(e=>{const b=e.getBoundingClientRect();return b.width>0&&b.right>innerWidth+1}).slice(0,12).map(e=>({tag:e.tagName,id:e.id,class:e.className,right:e.getBoundingClientRect().right}))}));
  assert(overflow.scroll<=width+1,`No horizontal overflow (${theme}): ${JSON.stringify(overflow)}`);
  await examples.screenshot({path:out+`/examples-${width}-${theme}.png`});
  await summary.focus();await page.keyboard.press('Space');
  assert(!await page.locator('#trySampleModel').isVisible(),'Keyboard closes example controls');
 }
 await page.setViewportSize({width:1366,height:900});
 await summary.click();await page.locator('#sampleModelSelect').selectOption('onnx-mnist-8');
 await page.locator('#trySampleModel').click();await phase('complete');
 assert.match(await page.locator('#selectedModelName').textContent(),/mnist/i,'Example chooser still runs the selected model');
 assert.deepEqual(errors,[]);const report={status:'passed',base,browser:process.env.BROWSER==='webkit'?'webkit':'chromium',stable_action:true,explicit_run:true,replace_same_file:true,error_recovery:true,drop:true,viewports:[320,390,820,1366],example_disclosure:true,errors};await writeFile(out+'/entry-browser.json',JSON.stringify(report,null,2));console.log(JSON.stringify(report));
}finally{await browser.close();await new Promise(r=>server.close(r));}
