import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
import {readLineageResource} from '../web/lineage/resource.js';
import {validateLineagePolicyResult} from '../web/lib/lineage-policy.js';
const server=createStaticTestServer(resolve('dist'));await new Promise(r=>server.listen(0,'127.0.0.1',r));const base='http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({headless:true,args:['--no-sandbox']}),context=await browser.newContext(),page=await context.newPage(),errors=[],requests=[];
const headers=await readFile('dist/_headers','utf8');
page.on('pageerror',e=>errors.push(e.message));context.on('request',r=>requests.push({method:r.method(),url:r.url()}));
await context.addInitScript(()=>{window.shared=[];window.openai={toolInput:{method:'nearest_even',policy:'candidate_parameters'},sendFollowUpMessage:async v=>window.shared.push(v)};});
await context.route('https://deepbom.org/**',async route=>{const u=new URL(route.request().url()),r=await route.fetch({url:base+u.pathname+u.search});const block=headers.split('\n\n').find(b=>b.startsWith(u.pathname+'\n')),cors=block?.includes('Access-Control-Allow-Origin: *');await route.fulfill({response:r,headers:{...r.headers(),...(cors?{'access-control-allow-origin':'*','cross-origin-resource-policy':'cross-origin'}:{})}});});
await context.route('https://mcp-host.invalid/panel',route=>route.fulfill({contentType:'text/html',body:readLineageResource().contents[0].text}));
try{
 await page.goto('https://mcp-host.invalid/panel');await page.waitForSelector('#lineageRun');await page.waitForFunction(()=>document.getElementById('lineagePolicy').value==='candidate_parameters');
 for(const [id,name] of [['lineageBaseline','fp32'],['lineageCandidate','int8']])await page.locator('#'+id).setInputFiles({name:'PRIVATE-'+name+'.onnx',mimeType:'application/octet-stream',buffer:await readFile('.local-validation/weight-lineage/'+name+'.onnx')});
 await page.locator('#lineageRun').click();await page.waitForFunction(()=>!document.getElementById('lineagePolicyDownload').disabled,null,{timeout:90000});
 assert((await page.locator('#lineagePolicyResult').textContent()).includes('ACCEPT'));assert.deepEqual(await page.evaluate(()=>window.shared),[]);
 const downloaded=page.waitForEvent('download');await page.locator('#lineagePolicyDownload').click();const a=JSON.parse(await readFile(await(await downloaded).path()));validateLineagePolicyResult(a.receipt,a.policy);
 await page.getByRole('button',{name:'Share result in chat'}).click();const shared=await page.evaluate(()=>window.shared);assert.equal(shared.length,1);assert(shared[0].prompt.includes(a.receipt.receipt_sha256));assert(!shared[0].prompt.includes('PRIVATE-'));
 await page.setViewportSize({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
 await page.locator('#lineagePolicy').selectOption('full_reference');assert(await page.getByRole('button',{name:'Share result in chat'}).isDisabled());
 assert.deepEqual(errors,[]);assert(!requests.some(r=>r.method!=='GET'||r.url.includes('PRIVATE-')));
 console.log('Remote MCP browser passed: cross-origin worker, common policy, validated receipt download, opt-in bounded chat sharing, mobile, no model upload.');
}catch(e){console.error({errors,status:await page.locator('#lineageStatus').textContent().catch(()=>null),requests});throw e;}finally{await browser.close();await new Promise(r=>server.close(r));}
