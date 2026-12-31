import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
try{
 const page=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,serviceWorkers:'block'}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 let release;const ready=new Promise(r=>release=r);await page.route('**/search/search-worker.js',async r=>{await ready;await r.continue();});
 await page.goto('http://127.0.0.1:'+server.address().port+'/',{waitUntil:'domcontentloaded'});
 await page.locator('.atlas-loading').waitFor({state:'attached'});const before=await page.locator('#modelAtlas').boundingBox();assert(before.height>=720);assert.equal(await page.locator('#modelAtlas').getAttribute('aria-busy'),'true');
 await page.emulateMedia({reducedMotion:'reduce'});assert.equal(await page.locator('.atlas-loading-points').evaluate(e=>getComputedStyle(e).animationName),'none');
 release();await page.waitForFunction(()=>document.querySelector('#modelAtlas')?.getAttribute('aria-busy')==='false',null,{timeout:90000});
 const after=await page.locator('#modelAtlas').boundingBox();assert(Math.abs(after.width-before.width)<2,'Loading changes frame width');assert(after.height>=720);
 const globe=page.locator('.atlas-orbit');await globe.scrollIntoViewIfNeeded();const b=await globe.boundingBox();assert.equal(await globe.evaluate(e=>getComputedStyle(e).touchAction),'none');
 const client=await page.context().newCDPSession(page),x=b.x+b.width/2,y=b.y+b.height/2;
 const yaw=await globe.getAttribute('data-yaw'),scroll=await page.evaluate(()=>scrollY);
 await client.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x,y}]});
 for(let i=1;i<=6;i++)await client.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:x+12*i,y:y+2*i}]});
 await client.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
 assert.notEqual(await globe.getAttribute('data-yaw'),yaw,'Touch drag does not rotate the globe');assert(Math.abs(await page.evaluate(()=>scrollY)-scroll)<2,'Globe drag scrolls the page');
 // A real touch tap on a visible model must select that exact nearest node.
 const node=globe.locator('[data-layer=holder]').first(),id=await node.getAttribute('data-model-id'),point=await node.locator('.atlas-dot').evaluate(e=>{const b=e.getBoundingClientRect();return{x:b.x+b.width/2,y:b.y+b.height/2};});
 await page.touchscreen.tap(point.x,point.y);await page.waitForFunction(id=>document.querySelector('[data-model-id="'+id+'"]')?.dataset.selected==='true',id);
 // Ordinary touch scroll remains available outside the interactive globe.
 await page.locator('#atlasTitle').scrollIntoViewIfNeeded();const title=await page.locator('#atlasTitle').boundingBox(),s=await page.evaluate(()=>scrollY);
 await client.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x:title.x+10,y:title.y+10}]});
 for(let i=1;i<=6;i++)await client.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:title.x+10,y:title.y+10-15*i}]});
 await client.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});await page.waitForTimeout(200);assert(await page.evaluate(()=>scrollY)>s+10,'Page touch scrolling is blocked outside the globe');
 assert.deepEqual(errors,[]);console.log('Map loading frame, reduced motion, real mobile touch rotation/selection and outside scrolling passed.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
