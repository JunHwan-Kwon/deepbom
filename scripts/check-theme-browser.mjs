import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('.'));
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const origin=`http://127.0.0.1:${server.address().port}`;
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const errors=[];
try {
  for (const osTheme of ['light','dark']) {
    const context=await browser.newContext({serviceWorkers:'block',colorScheme:osTheme});
    const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));
    await page.goto(origin+'/web/');await page.locator('#themeToggle').waitFor();
    for (const choice of ['light','dark']) {
      if (await page.getAttribute('html','data-theme')!==choice) {
        await page.locator('#themeToggle').focus();await page.keyboard.press('Enter');
        await page.waitForFunction(()=>!document.documentElement.dataset.themeSwapping);
        assert.equal(await page.evaluate(()=>document.activeElement.id),'themeToggle');
      }
      const colors=await page.evaluate(()=>{const s=getComputedStyle(document.documentElement);return {scheme:s.colorScheme,observed:s.getPropertyValue('--evidence-observed').trim(),predicted:s.getPropertyValue('--evidence-predicted').trim()};});
      assert.deepEqual(colors,choice==='dark'?{scheme:'dark',observed:'#8cb6dc',predicted:'#d6b077'}:{scheme:'light',observed:'#315e8b',predicted:'#8a632c'});
      for (const width of [320,390,768,1440]) {
        await page.setViewportSize({width,height:900});
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
        assert(!(await page.locator('body').innerText()).includes('\ufffd'));
      }
    }
    const second=await context.newPage();await second.goto(origin+'/web/');await second.locator('#themeToggle').waitFor();
    await page.locator('#themeToggle').click();
    await second.waitForFunction(()=>document.documentElement.dataset.theme==='light');
    await page.evaluate(()=>localStorage.removeItem('deepbom-color-theme-v1'));
    await second.waitForFunction(theme=>document.documentElement.dataset.theme===theme,osTheme);
    await context.close();
  }
  // Result controls are created only after analysis; an idle-page check cannot
  // catch native browser styling leaking into the graph toolbar and inspector.
  const results=await browser.newContext({serviceWorkers:'block',colorScheme:'light',viewport:{width:1440,height:1000}});
  const graph=await results.newPage();graph.on('pageerror',e=>errors.push(e.message));
  await graph.goto(origin+'/web/');
  await graph.locator('[data-entry-sample="tflite-mobilenet-v2-int8"]').click();
  await graph.waitForFunction(()=>document.body.dataset.workflowState==='audited',null,{timeout:180000});
  await graph.locator('#workflowRail [data-workflow-step="graph"]').click();
  await graph.locator('.nv-overview-op').filter({hasText:/depthwise/i}).first().click();
  for (const theme of ['light','dark']) {
    if (await graph.getAttribute('html','data-theme')!==theme) await graph.locator('#themeToggle').click();
    await graph.waitForFunction(()=>!document.documentElement.dataset.themeSwapping);
    const controls=await graph.evaluate(()=>{
      const token=name=>{const probe=document.createElement('span');probe.style.color=`var(${name})`;document.body.append(probe);const color=getComputedStyle(probe).color;probe.remove();return color;};
      const selectors=['#showModelSummary','#downloadModelViews','#graphViewChoice','.nv-toolbar input','.nv-detail-actions .primary-action','.nv-detail-actions .secondary-action'];
      return {accent:token('--accent'),onAccent:token('--on-accent'),ink:token('--ink'),surface:token('--surface'),line:token('--line-strong'),items:selectors.map(selector=>{
        const e=document.querySelector(selector),s=getComputedStyle(e);
        return {selector,color:s.color,background:s.backgroundColor,border:s.borderTopStyle,borderColor:s.borderTopColor,height:e.getBoundingClientRect().height,font:s.fontFamily};
      })};
    });
    for (const item of controls.items) {
      assert.equal(item.border,'solid',`${theme} ${item.selector} must not use native inset/outset borders`);
      assert(item.height>=36,`${theme} ${item.selector} is too small`);
      assert.match(item.font,/Inter/,`${theme} ${item.selector} must use the shared UI font`);
      if (item.selector.includes('primary-action')) {
        assert.equal(item.background,controls.accent);assert.equal(item.color,controls.onAccent);
      } else if (!item.selector.includes('secondary-action')) {
        assert.equal(item.background,controls.surface);assert.equal(item.color,controls.ink);assert.equal(item.borderColor,controls.line);
      }
    }
    for (const width of [390,1440]) {
      await graph.setViewportSize({width,height:1000});
      assert(await graph.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Result controls must not overflow on mobile');
      assert(await graph.locator('.nv-detail-actions .primary-action').isVisible());
    }
    await graph.locator('#showModelSummary').focus();
    await graph.keyboard.press('Tab');
    assert.equal(await graph.evaluate(()=>document.activeElement.id),'downloadModelViews');
    assert.equal(await graph.evaluate(()=>getComputedStyle(document.activeElement).outlineStyle),'solid');
  }
  await results.close();
  const context=await browser.newContext({serviceWorkers:'block',colorScheme:'light'});
  await context.addInitScript(()=>{Storage.prototype.setItem=()=>{throw Error('blocked')};Storage.prototype.getItem=()=>null;});
  const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));
  await page.goto(origin+'/web/');await page.locator('#themeToggle').click();
  await page.emulateMedia({colorScheme:'dark'});await page.waitForTimeout(80);
  await page.emulateMedia({colorScheme:'light'});await page.waitForTimeout(80);
  assert.equal(await page.getAttribute('html','data-theme'),'dark');
  assert.equal(await page.getAttribute('html','data-theme-source'),'user');
  await context.close();assert.deepEqual(errors,[]);
  console.log('Theme passed: OS/user palette matrix, keyboard focus, four widths, cross-tab sync, blocked storage, UTF-8, analyzed graph controls and mobile inspector.');
} finally {await browser.close();server.close();}
