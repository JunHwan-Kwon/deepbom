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
  const context=await browser.newContext({serviceWorkers:'block',colorScheme:'light'});
  await context.addInitScript(()=>{Storage.prototype.setItem=()=>{throw Error('blocked')};Storage.prototype.getItem=()=>null;});
  const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));
  await page.goto(origin+'/web/');await page.locator('#themeToggle').click();
  await page.emulateMedia({colorScheme:'dark'});await page.waitForTimeout(80);
  await page.emulateMedia({colorScheme:'light'});await page.waitForTimeout(80);
  assert.equal(await page.getAttribute('html','data-theme'),'dark');
  assert.equal(await page.getAttribute('html','data-theme-source'),'user');
  await context.close();assert.deepEqual(errors,[]);
  console.log('Theme passed: OS/user palette matrix, keyboard focus, four widths, cross-tab sync, blocked storage, UTF-8.');
} finally {await browser.close();server.close();}
