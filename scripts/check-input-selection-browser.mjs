import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(process.cwd());await new Promise(r=>server.listen(0,'127.0.0.1',r));server.prependListener('request',r=>{if(/^\/(search|evaluate)\//.test(r.url))r.url='/web'+r.url.replace(/\/(?=\?|$)/,'/index.html');});const browser=await chromium.launch({args:['--no-sandbox']});const p=await browser.newPage({serviceWorkers:'block'});const errors=[];p.on('pageerror',e=>errors.push(e.message));
try{
 await p.goto(`http://127.0.0.1:${server.address().port}/web/`);await p.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');await p.waitForFunction(()=>document.querySelector('#artifactEntry').dataset.phase==='ready');await p.locator('#runAudit').click();await p.waitForFunction(()=>document.querySelector('#artifactEntry').dataset.phase==='complete');
 const {readFile}=await import('node:fs/promises');const buffer=await readFile('web/samples/mnist-8.onnx');
 await p.locator('#fileInput').setInputFiles({name:'current.onnx',mimeType:'application/octet-stream',buffer});await p.waitForFunction(()=>document.querySelector('#artifactEntry').dataset.phase==='ready');
 await p.evaluate(()=>window.dispatchEvent(new CustomEvent('deepbom:compare-public',{cancelable:true,detail:{id:'public-fixture'}})));
 const frame=p.frameLocator('#comparisonWorkspace iframe');await frame.locator('#lineageCandidate').evaluate(async e=>{while(!e.files.length)await new Promise(r=>setTimeout(r,50));});assert.equal(await frame.locator('#lineageCandidate').evaluate(e=>e.files[0].name),'current.onnx');
 const result=await p.evaluate(async()=>{
  const bytes=await(await fetch('/web/samples/mnist-8.onnx')).arrayBuffer();const drop=names=>{const dt=new DataTransfer();names.forEach(name=>dt.items.add(new File([bytes],name)));document.querySelector('#dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:dt}));};
  drop(['new-selection.onnx']);await new Promise(r=>setTimeout(r,150));
  const originalSlice=File.prototype.slice;File.prototype.slice=function(...args){const b=originalSlice.apply(this,args);if(this.name==='slow.onnx'){const read=b.arrayBuffer.bind(b);b.arrayBuffer=async()=>{await new Promise(r=>setTimeout(r,350));return read();};}return b;};
  drop(['slow.onnx']);drop(['reference.onnx','deployment.onnx']);await new Promise(r=>setTimeout(r,500));File.prototype.slice=originalSlice;
  const pair={label:document.querySelector('#runAudit').textContent,selection:document.querySelector('#selectedModelName').textContent,roles:document.querySelector('.entry-pair').textContent};
  drop(['a.onnx','b.onnx','notes.txt']);await new Promise(r=>setTimeout(r,150));
  return {pair_after_old_header:pair,ambiguous_selection_phase:document.querySelector('#artifactEntry').dataset.phase};
 });
 assert.equal(result.pair_after_old_header.label,'Analyze & compare');
 assert.equal(result.pair_after_old_header.selection,'deployment.onnx');
 assert.equal(result.ambiguous_selection_phase,'unavailable','Two model roots plus a sidecar need an explicit package binding');
 // Chooser and drop both retain external-data files.
 await p.locator('#fileInput').setInputFiles([{name:'bound.onnx',mimeType:'application/octet-stream',buffer},{name:'weights.bin',mimeType:'application/octet-stream',buffer:Buffer.alloc(4)}]);
 await p.waitForFunction(()=>document.querySelector('#artifactEntry').dataset.phase==='ready'&&document.querySelector('#onnxExternalDataStatus').textContent.includes('1'));
 assert.match(await p.locator('#onnxExternalDataStatus').textContent(),/1/);
 // A late sidecar read cannot re-enable or relabel a newer pair.
 await p.evaluate(async()=>{
  const bytes=await(await fetch('/web/samples/mnist-8.onnx')).arrayBuffer(),original=File.prototype.arrayBuffer;
  File.prototype.arrayBuffer=async function(){if(this.name==='slow.bin')await new Promise(r=>setTimeout(r,300));return original.call(this);};
  const input=document.querySelector('#onnxExternalDataInput'),dt=new DataTransfer();dt.items.add(new File([new Uint8Array(4)],'slow.bin'));input.files=dt.files;input.dispatchEvent(new Event('change',{bubbles:true}));
  const pair=new DataTransfer();for(const name of ['new-reference.onnx','new-deployment.onnx'])pair.items.add(new File([bytes],name));document.querySelector('#dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:pair}));
  await new Promise(r=>setTimeout(r,450));File.prototype.arrayBuffer=original;
 });
 assert.equal(await p.locator('#runAudit').textContent(),'Analyze & compare');
 assert.equal(await p.locator('#selectedModelName').textContent(),'new-deployment.onnx');
 assert.equal(await p.locator('#onnxExternalDataInput').isDisabled(),false);
 // Embedded role changes must keep the workspace and actual comparison in sync.
 await p.locator('#fileInput').setInputFiles(['web/samples/mnist-8.onnx','web/samples/tensorrt_supported_probe.onnx']);
 await p.getByRole('button',{name:'Analyze & compare',exact:true}).click();
 const pairFrame=p.frameLocator('#comparisonWorkspace iframe');
 await pairFrame.locator('#lineageProcedureWarning button').waitFor({timeout:90000});
 await p.locator('#comparisonWorkspace iframe').evaluate(e=>e.dataset.retained='true');
 for(const reference of ['tensorrt_supported_probe.onnx','mnist-8.onnx']){
  await pairFrame.locator('#lineageProcedureWarning button').click();
  await pairFrame.locator('#lineageProcedureWarning button:not(:disabled)').waitFor({timeout:90000});
  const candidate=await pairFrame.locator('#lineageCandidate').evaluate(e=>e.files[0].name);
  assert.equal(await pairFrame.locator('#lineageBaseline').evaluate(e=>e.files[0].name),reference);
  assert.deepEqual(await p.locator('.entry-pair dd').allTextContents(),[reference+'×',candidate+'×']);
  assert.equal(await p.locator('#selectedModelName').textContent(),candidate);
  await p.getByRole('button',{name:'← Back to workspace',exact:true}).click();
  await p.getByRole('button',{name:'View comparison',exact:true}).click();
  assert.equal(await p.locator('#comparisonWorkspace iframe').getAttribute('data-retained'),'true');
 }
 for(const width of [320,390,1440])for(const theme of ['light','dark']){
  await p.setViewportSize({width,height:900});await p.evaluate(t=>document.documentElement.dataset.theme=t,theme);
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const button=p.getByRole('button',{name:'Swap reference and deployment'});assert(await button.isVisible());
  assert.match(await button.evaluate(e=>getComputedStyle(e).fontFamily),/Inter/);
 }
 assert.deepEqual(errors,[]);console.log(JSON.stringify({status:'passed',...result,sidecars:'chooser and stale read checked',themes:'light/dark at 320,390,1440'}));
}finally{await browser.close();server.close();}
