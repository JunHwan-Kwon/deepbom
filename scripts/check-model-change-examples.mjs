import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
import {validateWeightLineage} from '../web/lib/weight-lineage.js';
import {validateSemanticArtifactDiff} from '../web/lib/semantic-artifact-diff.js';
const manifest=JSON.parse(await readFile('web/samples/model-changes/manifest.json'));
for(const [name,record]of Object.entries(manifest.files)){const bytes=await readFile('web/samples/model-changes/'+name);assert.equal(bytes.length,record.bytes);assert.equal(createHash('sha256').update(bytes).digest('hex'),record.sha256);}
const built=process.env.DEEPBOM_CHANGE_DIST==='1';
const server=createStaticTestServer(built?process.cwd()+'/dist':process.cwd(),{directoryIndexes:true});
server.prependListener('request',req=>{const url=new URL(req.url,'http://localhost');if(!built&&(url.pathname==='/'||/^\/(search|guides|evaluate)\//.test(url.pathname)))url.pathname='/web'+url.pathname;req.url=url.pathname+url.search;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const base='http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({args:['--no-sandbox']}),page=await browser.newPage({viewport:{width:1200,height:900}}),errors=[];
page.on('pageerror',e=>errors.push(e.message));page.on('dialog',d=>d.type()==='beforeunload'?d.accept():d.dismiss());
try{
 for(const e of manifest.examples){
  await page.goto(base+(built?'/?example=':'/web/?example=')+e.id);
  const frame=page.frameLocator('#comparisonWorkspace iframe');
  await frame.locator('#lineageRun').waitFor({timeout:60000});
  await page.waitForFunction(()=>{const d=document.querySelector('#comparisonWorkspace iframe')?.contentDocument;return d?.getElementById('lineageResult')?.hidden===false||d?.getElementById('lineageRun')?.disabled===false;},null,{timeout:90000});
  if(!await frame.locator('#lineageResult').isVisible())await frame.locator('#lineageRun').click();
  await frame.locator('#lineageChanges h3').waitFor({timeout:90000});
  const text=await frame.locator('#lineageChanges').textContent();
  const download=page.waitForEvent('download');await frame.locator('#lineageSuiteDownload').click();const result=JSON.parse(await readFile(await(await download).path()));
  validateWeightLineage(result.entries[0].receipt);if(result.changes.semantic_diff)validateSemanticArtifactDiff(result.changes.semantic_diff);
  assert.equal(result.allowed_change,e.allowed_change);assert.equal(result.example.title,e.title);
  assert.equal(result.entries[0].receipt.baseline.sha256,manifest.files[e.reference].sha256);
  assert.equal(result.entries[0].receipt.candidate.sha256,manifest.files[e.candidate].sha256);
  if(e.id==='fine-tuned'){assert.equal(result.changes.policies.weights_only.decision,'pass');assert.equal(result.changes.weights.changed,4);assert.match(text,/Weights only/);assert.equal(result.entries[0].receipt.hypothesis.method,'fine_tune');}
  if(e.id==='framework-export'){assert.equal(result.changes.interfaces,'not_assessed');assert.equal(result.changes.weights.equal,4);assert.match(text,/PENDING/);}
  if(e.id==='interface'){assert.equal(result.changes.interfaces,'changed');assert.equal(result.changes.policies.preserve_interface_and_structure.decision,'block');}
  if(e.id==='structure')assert.equal(result.changes.policies.preserve_interface_and_structure.decision,'block');
  if(e.id==='fp32-int8'){assert.equal(result.entries[0].receipt.coverage.out_of_bound,0);assert.equal(result.changes.weights.changed,2);assert.equal(result.changes.weights.equal,2);}
  const htmlDownload=page.waitForEvent('download');await frame.locator('#lineageReviewDownload').click();const html=await readFile(await(await htmlDownload).path(),'utf8');assert(html.indexOf('What changed between')<html.indexOf('Results for every'));assert(html.includes(e.description.replaceAll('&','&amp;')));
  // A scope change reuses the sealed evidence, and must be retained in exports.
  await frame.locator('#lineageChangeScope').selectOption('weights_only');
  const again=page.waitForEvent('download');await frame.locator('#lineageSuiteDownload').click();const changed=JSON.parse(await readFile(await(await again).path()));assert.equal(changed.allowed_change,'weights_only');assert.equal(changed.entries[0].receipt.receipt_sha256,result.entries[0].receipt.receipt_sha256);
  const top=await frame.locator('#lineageChanges').evaluate(n=>n.getBoundingClientRect().top),procedureTop=await frame.locator('#lineageProcedures').evaluate(n=>n.getBoundingClientRect().top);assert(top<procedureTop);
  await page.setViewportSize({width:343,height:850});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert(await frame.locator('body').evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.setViewportSize({width:1200,height:900});
  console.log(e.id+': real browser comparison, shared IR/gate, export and mobile layout passed');
 }
 assert.deepEqual(errors,[]);
}finally{await browser.close();await new Promise(r=>server.close(r));}
