import {browserTestSite} from './browser-launch.mjs';
import assert from 'node:assert/strict';
import {mkdir} from 'node:fs/promises';
import {chromium} from 'playwright';
import {DOCUMENTATION_PAGES as pages} from '../web/guides/docs-catalog.js';
import {build} from 'esbuild';
const site=await browserTestSite(process.argv[2]);
const base=site.url;
const out=process.env.DEEPBOM_DOCS_OUTPUT_DIR;
if(out)await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const context=await browser.newContext({viewport:{width:1440,height:1000}}),page=await context.newPage();
const errors=[];page.on('pageerror',e=>errors.push(e.message));
try{
  for(const doc of pages){
    assert.equal((await page.goto(base+doc.path)).status(),200);
    await page.waitForSelector('.docs-search-open:visible');
    assert.equal(await page.locator('.docs-sidebar [aria-current=page]').getAttribute('href'),doc.path);
    assert.equal(await page.locator('main').count(),1);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`Desktop overflow: ${doc.path}`);
  }
  await page.goto(base+'/guides/');if(out)await page.screenshot({path:out+'/docs-desktop.png'});
  await page.keyboard.press('/');assert(await page.locator('#docs-search-dialog').evaluate(n=>n.open));
  await page.locator('#docs-search-input').fill('MACs');await page.waitForFunction(()=>document.getElementById('docs-search-results').children.length>0);
  const match=page.locator('#docs-search-results a[href*="/reference/calculations/"]').first();assert(await match.count());await match.click();
  await page.waitForURL('**/reference/calculations/**');assert(new URL(page.url()).hash);
  assert(await page.locator('#macs').evaluate(n=>Math.abs(n.getBoundingClientRect().top)<150));
  await page.locator('.docs-search-open').click();await page.locator('#docs-search-input').fill('내보내기');
  await page.waitForFunction(()=>document.getElementById('docs-search-results').textContent.includes('Export'));
  await page.locator('#docs-search-input').fill('zzzz-no-match');await page.waitForFunction(()=>document.getElementById('docs-search-status').textContent.includes('No matching'));
  await page.keyboard.press('Escape');await page.waitForFunction(()=>document.activeElement.classList.contains('docs-search-open'));
  await page.goto(base+'/guides/cli/reference/');await page.locator('#command-search').fill('audit');
  assert(await page.locator('[data-command-row]:visible').count()>0);
  await page.goto(base+'/guides/cli/');assert(await page.locator('.book-copy').count()>0);
  await page.locator('.docs-toc a').first().click();assert(new URL(page.url()).hash);
  await page.setViewportSize({width:390,height:844});
  for(const doc of pages){
    await page.goto(base+doc.path);await page.waitForSelector('.docs-search-open:visible');
    assert.equal(await page.locator('.docs-menu').evaluate(n=>n.open),false);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`Mobile overflow: ${doc.path}`);
  }
  await page.goto(base+'/guides/');if(out)await page.screenshot({path:out+'/docs-mobile.png'});
  await page.locator('.docs-menu>summary').click();assert(await page.locator('.docs-menu').evaluate(n=>n.open));
  await page.locator('.docs-sidebar a[href="/guides/reference/exports/"]').click();await page.waitForURL('**/reference/exports/');
  await page.emulateMedia({colorScheme:'dark'});if(out)await page.screenshot({path:out+'/docs-dark-mobile.png'});
  await page.locator('.docs-search-open').click();await page.locator('#docs-search-input').fill('spdx');
  await page.waitForFunction(()=>document.getElementById('docs-search-results').children.length>0);
  assert(await page.locator('#docs-search-dialog').evaluate(n=>n.scrollWidth<=n.clientWidth+1));
  // The shared shell must not depend on JS for content, navigation or anchor links.
  const nojs=await browser.newContext({javaScriptEnabled:false,viewport:{width:390,height:844}}),staticPage=await nojs.newPage();
  await staticPage.goto(base+'/guides/reference/calculations/');
  assert(await staticPage.locator('.docs-sidebar a[href="/guides/reference/exports/"]').isVisible());
  assert(await staticPage.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await nojs.close();
  // Search failure stays visible and can be retried, without hiding the navigation.
  await page.keyboard.press('Escape');await page.route('**/search-index.json',r=>r.fulfill({status:503,body:'Unavailable'}));
  await page.goto(base+'/guides/');await page.locator('.docs-search-open').click();await page.locator('#docs-search-input').fill('schema');
  await page.waitForFunction(()=>document.getElementById('docs-search-status').textContent.includes('could not load'));
  await page.unroute('**/search-index.json');await page.locator('#docs-search-input').fill('schemas');await page.waitForFunction(()=>document.getElementById('docs-search-results').children.length>0);
  await page.keyboard.press('Escape');
  // Verify all navigator help links use the intended workflow, independent of continuation.
  const widget=await build({stdin:{contents:'import {mountWorkflowGuide} from "./web/lib/workflow-guide-view.js"; window.mountGuide=mountWorkflowGuide;',resolveDir:process.cwd()},bundle:true,write:false,format:'iife'});
  await page.setContent('<div id="guide"></div>');await page.addScriptTag({content:widget.outputFiles[0].text});
  await page.evaluate(()=>window.mountGuide(document.getElementById('guide'),{format:'onnx',inspect:async()=>{}}));
  await page.locator('details').evaluate(n=>n.open=true);await page.locator('select').selectOption('exports');
  assert.equal(await page.locator('[data-action=workflow-docs]').getAttribute('href'),'https://deepbom.org/guides/reference/exports/');
  await page.locator('select').selectOption('provenance');assert.equal(await page.locator('[data-action=workflow-docs]').getAttribute('href'),'https://deepbom.org/guides/reference/provenance/');
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({base,status:'passed',pages:pages.length,desktop:true,mobile:true,dark:true,noJavaScript:true,search:true,searchFailureRecovery:true,anchors:true,cliSearch:true,workflowLinks:true,pageErrors:errors}));
}finally{await browser.close();await site.close();}
