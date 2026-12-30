import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {chromium} from 'playwright';
import {comparisonChanges,changeSummaryMarkup} from '../web/lib/comparison-changes.js';
import {buildConversionReview,conversionReviewMarkup,procedureResultsMarkup} from '../web/lib/conversion-review.js';
import {procedureOutcome} from '../web/lib/comparison-procedures.js';
import {ANALYZER_SEMANTIC_VERSION} from '../web/lib/app-config.js';
import {ANALYZER_BUILD_COMMIT,ANALYZER_BUILD_SOURCE_STATE,ANALYZER_BUNDLE_CONTENT_SHA256,RULEPACK_SHA256} from '../web/lib/build-metadata.js';
import {standardizeSocialMetadata} from './site-social.mjs';
import {createStaticTestServer} from './static-test-server.mjs';
const root='web/samples/model-changes/',out='web/guides/compare-model-artifacts/examples/';
const manifest=JSON.parse(await readFile(root+'manifest.json')),cache=new Map();
function cli(args){const r=spawnSync(process.execPath,['bin/deepbom.mjs',...args,'--compact'],{encoding:'utf8',maxBuffer:16*1024**2,timeout:60000});if(![0,3].includes(r.status))throw Error(r.stderr||String(r.error));return JSON.parse(r.stdout);}
async function inspect(name){if(!cache.has(name)){const bytes=await readFile(root+name);if(createHash('sha256').update(bytes).digest('hex')!==manifest.files[name].sha256)throw Error('Demo identity mismatch');cache.set(name,{bytes,analysis:cli(['audit',root+name])});}return cache.get(name);}
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const header='<header class="brief-header"><a class="brand" href="/">DEEPBOM</a><nav class="brief-nav" aria-label="Main navigation"><a href="/">Workspace</a><a href="/about/">About</a><a href="/get-started/">Get started</a><a href="/guides/">Docs</a><a href="/evaluate/">For reviewers</a></nav></header>';
const footer='<footer class="brief-footer"><a href="/guides/compare-model-artifacts/#change-examples">All change examples</a> · <a href="/evaluate/regulatory/">Regulatory review</a> · <a href="/">Workspace</a></footer>';
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const server=createStaticTestServer(resolve('.'),{directoryIndexes:true});server.prependListener('request',req=>{if(/^\/(evaluate|guides)\//.test(req.url))req.url='/web'+req.url;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base='http://127.0.0.1:'+server.address().port;
try{
 for(const e of manifest.examples){
  const a=await inspect(e.reference),b=await inspect(e.candidate);
  const receipt=cli(['lineage',root+e.reference,root+e.candidate,'--lineage-method',e.method]);
  const changes=comparisonChanges({baselineAnalysis:a.analysis,candidateAnalysis:b.analysis,baselineBytes:a.bytes,candidateBytes:b.bytes,receipt});
  const review=buildConversionReview({receipt,baselineAnalysis:a.analysis,candidateAnalysis:b.analysis});
  const context={schema:'deepbom.comparison_session.v1',created_at:new Date().toISOString(),analyzer_version:ANALYZER_SEMANTIC_VERSION,build_commit:ANALYZER_BUILD_COMMIT,source_state:ANALYZER_BUILD_SOURCE_STATE,bundle_sha256:ANALYZER_BUNDLE_CONTENT_SHA256,rulepack_sha256:RULEPACK_SHA256,mode:'manual',outcomes:[procedureOutcome(receipt)],changes,allowed_change:e.allowed_change,example:{title:e.title,description:e.description,origin:manifest.origin}};
  const dir=out+e.id+'/';await mkdir(dir,{recursive:true});
  await writeFile(dir+'evidence.json',JSON.stringify({...context,entries:[{receipt,policy:null}]},null,2)+'\n');
  const record=`<p>DB-CHANGE-${receipt.receipt_sha256.slice(0,16)} · ${esc(context.created_at)}<br>Analyzer ${esc(context.analyzer_version)} · Build ${esc(context.build_commit)} (${esc(context.source_state)})</p>`;
  const identities=`<dl class="review-identities"><dt>Reference: ${esc(e.reference)}</dt><dd>${receipt.baseline.sha256}</dd><dt>Candidate: ${esc(e.candidate)}</dt><dd>${receipt.candidate.sha256}</dd></dl>`;
  const boundary='<p><strong>Establishes:</strong> observed file changes and scope under a named procedure. <strong>Does not establish:</strong> accuracy, equivalence, production history or release approval.</p><p>Reviewer: ____________________ Date: ____________<br>Disposition / approval record: ____________________</p>';
  const head=`<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${esc(e.title)}: model change review | DEEPBOM</title><meta name="description" content="${esc(e.description)}"><link rel="canonical" href="https://deepbom.org/guides/compare-model-artifacts/examples/${e.id}/"><link rel="stylesheet" href="/evaluate/evaluation.css"><link rel="stylesheet" href="/search/search.css"><script src="/web/lib/theme-ui.js"></script>`;
  const style='<style>main.brief-main{margin-inline:auto}.review-identities{overflow-wrap:anywhere;font-size:12px}.review-identities dd{margin:0 0 8px}.review-stats{display:flex;gap:24px}.review-stats strong{display:block}.review-glyph{display:flex;height:12px}.review-glyph span{background:#28745b}.review-legend{display:flex;flex-wrap:wrap;gap:12px}main table{font-size:.85rem}.record-digest{overflow-wrap:anywhere;font-size:12px}.summary-only{max-width:900px;margin:auto;padding:24px}.summary-only h1{font-size:28px}.summary-only h3{font-size:18px}.summary-only .change-summary{padding:12px}.summary-only p,.summary-only dl,.summary-only li{font-size:11px}@media print{@page{size:A4;margin:12mm}.summary-only{padding:0;color:#16251e;background:white}.summary-only nav{display:none}.summary-only h1{font-size:24px}.summary-only p{margin:5px 0}.summary-only .change-summary{margin:10px 0;padding:8px}.summary-only ul{margin:6px 0}}</style>';
  const title=`<h1>${esc(e.title)}</h1><p><strong>Synthetic teaching pair.</strong> ${esc(e.description)}</p>`;
  const evidence=`<p><a href="/?example=${e.id}">Try this pair in Workspace</a> · <a href="./summary.pdf">One-page PDF</a> · <a href="./evidence.json" download>Full evidence JSON</a></p>`;
  await writeFile(dir+'index.html',standardizeSocialMetadata(`<!doctype html><html lang="en"><head>${head}${style}</head><body>${header}<main class="brief-main">${title}${evidence}${record}${identities}<p class="record-digest">Bundle SHA-256: ${context.bundle_sha256}<br>Rulepack SHA-256: ${context.rulepack_sha256}</p>${boundary}${changeSummaryMarkup(changes,e.allowed_change).replaceAll('<h3','<h2').replaceAll('</h3>','</h2>')}${procedureResultsMarkup(context).replaceAll('<h3','<h2').replaceAll('</h3>','</h2>')}${conversionReviewMarkup(review).replaceAll('<h4>','<h3>').replaceAll('</h4>','</h3>')}</main>${footer}</body></html>`));
  await writeFile(dir+'summary.html',`<!doctype html><html lang="en"><head>${head.replace(/<link rel="canonical"[^>]*>/,'')}${style}</head><body class="summary-only"><nav><a href="./">Full review</a> · <a href="/">Workspace</a></nav>${title}${record}${identities}${changeSummaryMarkup(changes,e.allowed_change)}<p>Procedure: ${esc(e.method)} · ${esc(receipt.status)} · ${receipt.coverage.compared_values} paired values read. Full procedure, IR, policy results and provenance: deepbom.org/guides/compare-model-artifacts/examples/${e.id}/</p>${boundary}</body></html>`);
  const page=await browser.newPage();await page.goto(base+'/'+dir+'summary.html');await page.evaluate(()=>document.fonts.ready);await page.pdf({path:dir+'summary.pdf',format:'A4',preferCSSPageSize:true,printBackground:true});await page.close();
  console.log(e.id,JSON.stringify({interfaces:changes.interfaces,weights:changes.weights,gate:changes.policies[e.allowed_change]?.decision||(e.allowed_change==='any'?'not_requested':'pending'),receipt:receipt.status}));
 }
 const links='<table class="fact-table"><thead><tr><th>Change</th><th>Try</th><th>Review record</th></tr></thead><tbody>'+manifest.examples.map(e=>`<tr><th>${esc(e.title)}</th><td><a href="/?example=${e.id}">Open pair</a></td><td><a href="/guides/compare-model-artifacts/examples/${e.id}/">HTML</a> · <a href="/guides/compare-model-artifacts/examples/${e.id}/summary.pdf">PDF</a></td></tr>`).join('')+'</tbody></table>';
 const guide='web/guides/compare-model-artifacts/index.html';await writeFile(guide,(await readFile(guide,'utf8')).replace(/<div data-change-examples>[\s\S]*?<\/div>/,'<div data-change-examples>'+links+'</div>'));
}finally{await browser.close();await new Promise(r=>server.close(r));}
