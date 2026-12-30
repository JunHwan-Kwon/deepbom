import {gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
import {readFile,stat,readdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {DOCUMENTATION_PAGES as pages,DOCUMENTATION_GROUPS as groups} from '../web/guides/docs-catalog.js';
import {WORKFLOW_DOCUMENTATION as workflows} from '../web/lib/documentation-links.js';
import {DEEPBOM_WORKFLOWS} from '../web/lib/workflow-catalog.js';
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const manifest=JSON.parse(await readFile('dist/guides/sources.json','utf8'));
const search=JSON.parse(await readFile('dist/guides/search-index.json','utf8'));
const sitemap=await readFile('dist/sitemap.xml','utf8');
assert.equal(manifest.pages.length,pages.length);assert.equal(new Set(pages.map(p=>p.path)).size,pages.length);
assert.deepEqual(Object.keys(workflows).sort(),DEEPBOM_WORKFLOWS.map(w=>w.id).sort());
const pagePaths=new Set(pages.map(p=>p.path)), documents=new Map();
let checkedLinks=0;
async function sourcePages(directory) {
  const found=[];for(const entry of await readdir(directory,{withFileTypes:true})){
    const name=path.join(directory,entry.name);if(entry.isDirectory())found.push(...await sourcePages(name));else if(entry.name==='index.html')found.push('/'+path.relative('web',path.dirname(name)).replaceAll(path.sep,'/')+'/');
  }return found;
}
assert.deepEqual((await sourcePages('web/guides')).sort(),[...pagePaths].sort(),'Every guide needs a catalog entry');
for(const page of pages){
  assert(groups.some(([id])=>id===page.group));
  const html=await readFile(`dist${page.path}index.html`,'utf8');documents.set(page.path,html);
  assert.equal([...html.matchAll(/<main\b/g)].length,1,page.path);
  assert.equal([...html.matchAll(/<h1\b/g)].length,1,page.path);
  assert(html.includes(`rel="canonical" href="https://deepbom.org${page.path}"`));
  assert(html.includes(`href="${page.path}" aria-current="page"`));
  assert(html.includes('aria-label="Documentation"'));assert(html.includes('aria-label="On this page"'));
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);assert.equal(new Set(ids).size,ids.length,`Duplicate id: ${page.path}`);
  const source=manifest.pages.find(p=>p.path===page.path);assert.equal(hash(await readFile(source.source)),source.sha256);
  assert(search.records.some(r=>r.url.split('#')[0]===page.path),`No search content: ${page.path}`);
  assert(sitemap.includes(`<loc>https://deepbom.org${page.path}</loc>`));
}
async function linkExists(href,from){
  const url=new URL(href.replaceAll('&amp;','&'),`https://deepbom.org${from}`);
  if(url.origin!=='https://deepbom.org')return;
  const pathname=decodeURIComponent(url.pathname);
  // Dynamic Worker endpoints are checked by the library API contract suite.
  if(new Set(["/api/library/feed.xml","/api/library/lookup"]).has(pathname)){checkedLinks++;return;}
  let html=documents.get(pathname);
  if(!html){
    const candidates=pathname.endsWith('/')?[`dist${pathname}index.html`]:[`dist${pathname}`,`dist${pathname}.html`,`dist${pathname}/index.html`];
    let file;for(const name of candidates){try{if((await stat(name)).isFile()){file=name;break;}}catch{}}
    assert(file,`Missing link ${href} from ${from}`);
    if(file.endsWith('.html'))html=await readFile(file,'utf8');
  }
  if(pathname==='/search/'&&new URLSearchParams(url.hash.slice(1)).has('model')){
    const params=new URLSearchParams(url.hash.slice(1)),catalog=JSON.parse(await readFile('dist/search/data/catalog.json')),index=JSON.parse(gunzipSync(await readFile('dist/search/data/'+catalog.index.file)));
    for(const [key,id]of params){assert(['model','compare'].includes(key),'Unknown model link state');assert(index.models.some(m=>m.id===id),'Unknown model link identity: '+id);}
    checkedLinks++;return;
  }
  if(url.hash&&html){const fragment=decodeURIComponent(url.hash.slice(1));assert([...html.matchAll(/\bid="([^"]+)"/g)].some(m=>m[1]===fragment),`Missing anchor ${href} from ${from}`);}
  checkedLinks++;
}
for(const [pathname,html] of documents)for(const match of html.matchAll(/<(?:a|link)\b[^>]*\bhref="([^"]+)"/g))await linkExists(match[1],pathname);
for(const route of Object.values(workflows))await linkExists(route,'/guides/');
for(const row of search.records){assert(pagePaths.has(row.url.split('#')[0]));await linkExists(row.url,'/guides/');assert(row.text.length>0);}
assert.equal(hash(await readFile(manifest.generator.path)),manifest.generator.sha256);
const handbook=documents.get('/guides/cli/');assert(!handbook.includes('output formats do not include SPDX'));assert(handbook.includes('--output-format spdx-3.0.1'));
assert(documents.get('/guides/reference/exports/').includes('aiPackageDeclaration'));
assert(documents.get('/guides/reference/calculations/').includes('The complete total remains unknown'));
console.log(JSON.stringify({status:'passed',pages:pages.length,sections:search.records.length,checkedLinks,workflowDocumentation:Object.keys(workflows).length,sourceDigests:true,canonicalURLs:true,sitemap:true}));
