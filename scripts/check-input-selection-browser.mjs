import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(process.cwd());await new Promise(r=>server.listen(0,'127.0.0.1',r));const browser=await chromium.launch({args:['--no-sandbox']});const p=await browser.newPage({serviceWorkers:'block'});const errors=[];p.on('pageerror',e=>errors.push(e.message));
try{
 await p.goto(`http://127.0.0.1:${server.address().port}/web/`);await p.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');await p.waitForFunction(()=>document.querySelector('#artifactEntry').dataset.phase==='ready');await p.locator('#runAudit').click();await p.waitForFunction(()=>document.querySelector('#artifactEntry').dataset.phase==='complete');
 const result=await p.evaluate(async()=>{
  const bytes=await(await fetch('/web/samples/mnist-8.onnx')).arrayBuffer();const drop=names=>{const dt=new DataTransfer();names.forEach(name=>dt.items.add(new File([bytes],name)));document.querySelector('#dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:dt}));};
  drop(['new-selection.onnx']);await new Promise(r=>setTimeout(r,150));
  const originalOpen=window.open,add=window.addEventListener;let listener,nonce,sent;
  const child={postMessage(data){sent=data.file.name;}};window.open=url=>{nonce=new URLSearchParams(url.split('#')[1]).get('transfer');return child;};window.addEventListener=function(type,fn,...args){if(type==='message')listener=fn;return add.call(this,type,fn,...args);};
  window.dispatchEvent(new CustomEvent('deepbom:compare-public',{cancelable:true,detail:{id:'public-fixture'}}));listener({origin:location.origin,source:child,data:{nonce,type:'deepbom-comparison-ready'}});listener({origin:location.origin,source:child,data:{nonce,type:'deepbom-comparison-received'}});window.open=originalOpen;window.addEventListener=add;
  const originalSlice=File.prototype.slice;File.prototype.slice=function(...args){const b=originalSlice.apply(this,args);if(this.name==='slow.onnx'){const read=b.arrayBuffer.bind(b);b.arrayBuffer=async()=>{await new Promise(r=>setTimeout(r,350));return read();};}return b;};
  drop(['slow.onnx']);drop(['reference.onnx','deployment.onnx']);await new Promise(r=>setTimeout(r,500));File.prototype.slice=originalSlice;
  const pair={label:document.querySelector('#runAudit').textContent,selection:document.querySelector('#selectedModelName').textContent,roles:document.querySelector('.entry-pair').textContent};
  drop(['a.onnx','b.onnx','notes.txt']);await new Promise(r=>setTimeout(r,150));
  return {public_comparison_file:sent,pair_after_old_header:pair,ambiguous_selection_phase:document.querySelector('#artifactEntry').dataset.phase};
 });
 assert.equal(result.public_comparison_file,'new-selection.onnx','Comparison must use the current selection, not the last analyzed file');
 assert.equal(result.pair_after_old_header.label,'Analyze and compare');
 assert.equal(result.pair_after_old_header.selection,'deployment.onnx');
 assert.equal(result.ambiguous_selection_phase,'unavailable','Two model roots plus a sidecar need an explicit package binding');
 // Chooser and drop both retain external-data files.
 const {readFile}=await import('node:fs/promises');const buffer=await readFile('web/samples/mnist-8.onnx');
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
 assert.equal(await p.locator('#runAudit').textContent(),'Analyze and compare');
 assert.equal(await p.locator('#selectedModelName').textContent(),'new-deployment.onnx');
 assert.equal(await p.locator('#onnxExternalDataInput').isDisabled(),false);
 for(const width of [320,390,1440])for(const theme of ['light','dark']){
  await p.setViewportSize({width,height:900});await p.evaluate(t=>document.documentElement.dataset.theme=t,theme);
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  const button=p.getByRole('button',{name:'Swap reference and deployment'});assert(await button.isVisible());
  assert.match(await button.evaluate(e=>getComputedStyle(e).fontFamily),/Inter/);
 }
 assert.deepEqual(errors,[]);console.log(JSON.stringify({status:'passed',...result,sidecars:'chooser and stale read checked',themes:'light/dark at 320,390,1440'}));
}finally{await browser.close();server.close();}
