import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {chromium,webkit} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.LIVE_URL||'http://127.0.0.1:'+server.address().port,engine=process.env.DEEPBOM_ATLAS_BROWSER==='webkit'?webkit:chromium;
const browser=await engine.launch({headless:true,...(engine===chromium?{args:['--no-sandbox']}:{executablePath:process.env.DEEPBOM_ATLAS_EXECUTABLE})});
try{
 const page=await browser.newPage({viewport:{width:1280,height:900},hasTouch:true,serviceWorkers:'block',extraHTTPHeaders:{'x-deepbom-usage-test':'1'}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 const globe=page.locator('.atlas-orbit'),motion=page.locator('[data-atlas-motion]'),inner=globe.locator('[data-layer=evidence][data-hub=true]');
 const state=s=>page.waitForFunction(s=>document.querySelector('.atlas-orbit')?.dataset.motion===s,s);
 const yaw=async()=>Number(await globe.getAttribute('data-yaw'));
 const still=async()=>{const a=await yaw();await page.waitForTimeout(180);assert.equal(await yaw(),a);};
 const resume=async()=>{await page.mouse.move(0,0);await page.evaluate(()=>document.activeElement.blur());if(await motion.getAttribute('aria-pressed')!=='true')await motion.click();await state('running');};
 await page.goto(base+'/');await page.locator('#atlasSection').scrollIntoViewIfNeeded();await inner.first().waitFor({timeout:90000});await globe.scrollIntoViewIfNeeded();await state('running');
 const holders=()=>globe.locator('[data-layer=holder]').evaluateAll(ns=>ns.map(n=>n.getAttribute('transform'))),fixed=await holders(),start=await yaw();await page.waitForTimeout(200);
 assert.notEqual(await yaw(),start);assert.deepEqual(await holders(),fixed);assert.equal(await globe.locator('[data-layer=holder]').count(),92);
 await motion.click();await state('paused');await still();assert.equal(await motion.getAttribute('aria-pressed'),'false');
 await page.emulateMedia({reducedMotion:'reduce'});await page.waitForFunction(()=>document.querySelector('[data-atlas-motion]').disabled);await page.emulateMedia({reducedMotion:'no-preference'});await page.waitForFunction(()=>!document.querySelector('[data-atlas-motion]').disabled);
 const a=await yaw(),partId=await inner.last().getAttribute('data-orbit-id');await inner.last().locator('.atlas-dot').click();await state('paused');const delta=Math.abs(await yaw()-a);assert(delta>.001&&delta<=Math.PI+.01,'Arc');await still();const focused=globe.locator('[data-orbit-id="'+partId+'"]');assert(Number(await focused.getAttribute('data-depth'))>40);assert.match(await focused.getAttribute('transform'),/translate\(350\.00 /);
 const panel=await page.locator('.atlas-panel').innerText(),box=await inner.first().boundingBox();await page.mouse.move(box.x+box.width/2,box.y+box.height/2);await page.mouse.down();await page.mouse.move(box.x+100,box.y+box.height/2,{steps:6});await page.mouse.up();assert.equal(await page.locator('.atlas-panel').innerText(),panel,'Drag');await inner.first().focus();await page.keyboard.press('Enter');await state('paused');await page.waitForFunction(()=>document.querySelector('#modelAtlas')?.getAttribute('aria-busy')==='false');
 await resume();await page.emulateMedia({reducedMotion:'reduce'});await state('paused');await still();await page.emulateMedia({reducedMotion:'no-preference'});await resume();
 await page.evaluate(()=>{Object.defineProperty(document,'hidden',{configurable:true,value:true});document.dispatchEvent(new Event('visibilitychange'));});await state('paused');await still();
 await page.evaluate(()=>{delete document.hidden;document.dispatchEvent(new Event('visibilitychange'));});await resume();
 await page.evaluate(()=>{document.body.style.paddingBottom='200vh';scrollTo(0,document.body.scrollHeight);});await state('paused');await still();await globe.scrollIntoViewIfNeeded();await resume();
 await page.emulateMedia({reducedMotion:'reduce'});await state('paused');const at=await inner.first().getAttribute('transform');await page.setViewportSize({width:390,height:844});assert.equal(await inner.first().getAttribute('transform'),at);await page.waitForFunction(()=>[...document.querySelectorAll('.atlas-orbit [data-hub=true] .atlas-hit')].every(n=>n.getBoundingClientRect().width>=43.8),null,{timeout:3000});
 assert(await page.locator('.atlas-orbit-key button').first().isVisible());assert.deepEqual(errors,[]);console.log('PASS');
}finally{await browser.close();await new Promise(r=>server.close(r));}
