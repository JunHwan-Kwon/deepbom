import {standardizeSiteHeader} from './site-header.mjs';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import path from 'node:path';
import {gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {modelPresentation,modelPagePath,modelFormat,modelShape,modelSize} from '../web/lib/model-presentation.js';
import {inspectionFactsLoader} from './entry-inspection-facts.mjs';
import {publishedInspections,graphInsights,inspectionSummary} from './model-page-evidence.mjs';
import {compositionHtml,neighborTasks,modelDescription,evidenceSections} from './model-page-sections.mjs';
import {compareGraphSummaries} from '../web/lib/model-search-graph.js';

export const escapeHtml=value=>String(value??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
const e=escapeHtml;
export function safeLink(value){
 if(typeof value!=='string'||/[\u0000-\u0020\\]/.test(value))return null;
 if(value.startsWith('/')&&!value.startsWith('//'))return value;
 try{const u=new URL(value);return u.protocol==='https:'&&!u.username&&!u.password?u.href:null;}catch{return null;}
}
const link=(label,url)=>safeLink(url)?`<a href="${e(safeLink(url))}">${e(label)}</a>`:e(label);
const section=(title,body)=>`<section><h2>${e(title)}</h2>${body}</section>`;
function shell({title,description,url,body,indexable=true}) {
 const canonical='https://deepbom.org'+url;
 const breadcrumb={'@context':'https://schema.org','@type':'BreadcrumbList',itemListElement:[{'@type':'ListItem',position:1,name:'DEEPBOM',item:'https://deepbom.org/'},{'@type':'ListItem',position:2,name:'Models',item:'https://deepbom.org/models/'},...(url==='/models/'?[]:[{'@type':'ListItem',position:3,name:title,item:canonical}])]};
 const structured={'@context':'https://schema.org','@graph':[{'@type':url==='/models/'?'CollectionPage':'WebPage','@id':canonical,url:canonical,name:title,description,inLanguage:'en',isPartOf:{'@type':'WebSite',name:'DEEPBOM',url:'https://deepbom.org/'}},breadcrumb]};
 return standardizeSiteHeader(`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${e(title)} | DEEPBOM</title><meta name="description" content="${e(description)}"><link rel="canonical" href="${e(canonical)}">${indexable?'':'<meta name="robots" content="noindex,follow">'}<meta name="twitter:card" content="summary_large_image"><meta property="og:type" content="website"><meta property="og:title" content="${e(title)}"><meta property="og:description" content="${e(description)}"><meta property="og:url" content="${e(canonical)}"><meta property="og:image" content="https://deepbom.org/web/og-image.png"><link rel="stylesheet" href="/evaluate/evaluation.css"><link rel="stylesheet" href="/web/operator-family.css"><link rel="stylesheet" href="/web/models.css"><script src="/web/lib/theme-ui.js"></script>${url==='/models/'?'<script type="module" src="/web/lib/model-directory.js"></script>':''}<script type="application/ld+json">${JSON.stringify(structured).replaceAll('<','\\u003c')}</script></head><body><a class="model-skip" href="#main">Skip to model evidence</a><header class="brief-header"><a class="brand" href="/">DEEPBOM</a><nav class="brief-nav" aria-label="Main navigation"><a href="/">Workspace</a><a href="/about/">About</a><a href="/get-started/">Get started</a><a href="/guides/">Docs</a><a href="/evaluate/">For reviewers</a></nav><button id="themeToggle" type="button"><span id="themeToggleLabel">Theme</span></button></header><main id="main" class="brief-main model-page"><nav aria-label="Breadcrumb">${link('Models','/models/')}</nav>${body}</main><footer class="brief-main model-footer">${link('Analyze your own model','/')} · ${link('How model comparison works','/guides/model-search/')} · ${link('Licenses and notices','/terms')} · ${link('Report or request removal','/support')}</footer></body></html>\n`);
}
export function renderModelPage(row,{snapshot,neighbors=[],related=[]}={}) {
 row={...row,bom:safeLink(row.bom)};
 const view=modelPresentation(row),url=row.href||modelPagePath(row.title),format=modelFormat(row.format);
 const title=`${row.title}${row.variant?' · '+row.variant:''} — ${format} model evidence`;
 const description=modelDescription(row);
 const facts=`<dl class="model-facts">${view.facts.map(([label,value])=>`<div><dt>${e(label)}</dt><dd>${e(value)}</dd></div>`).join('')}</dl>`;
 const actions=[row.structure?link(view.graph?'Compare structure':'Compare tensors',row.structure):'',row.bom?link('Download CycloneDX BOM',row.bom).replace('<a ',row.bom.startsWith('/')?`<a download="${e(row.id)}.cdx.json" `:'<a '):'',link('Inspection & BOM','/search/#evidence='+encodeURIComponent(row.id))].filter(Boolean).join('');
 const tasks=view.tasks.map(t=>`<li><strong>${t.basis==='inferred'?'Inferred task':'Declared task'}:</strong> ${e(t.declared_task||t.task)}${t.normalization?` <small>(${e(t.declared_task)} + recorded image input)</small>`:''}${t.basis==='inferred'?`<p>${e(t.inputs.map(modelShape).join(', '))} → ${e(t.outputs.map(modelShape).join(', '))}. ${e(t.reason)}</p>`:''}</li>`).join('');
 const inventory=view.inventory.length?section(view.caption,compositionHtml(view,e)+`<details><summary>View all ${view.inventory.length} ${view.graph?'operator types':'stored types'}</summary><table class="fact-table"><thead><tr><th scope="col">${view.graph?'Operator':'Stored type'}</th><th scope="col">Count</th></tr></thead><tbody>${view.inventory.map(([name,count])=>`<tr><th scope="row">${e(name)}</th><td>${count.toLocaleString('en-US')}</td></tr>`).join('')}</tbody></table></details>`):'';
 const files=row.selected_files||[];
 const scope=section('What was inspected',`<p>${e(row.inspection_scope||view.scope)}</p>${view.note?`<p>${e(view.note)}</p>`:''}<p>${row.artifact_sha256===row.revision?'Artifact SHA-256 / source identifier':'Recorded revision / source identifier'}: <code>${e(row.revision)}</code></p>${row.artifact_sha256&&row.artifact_sha256!==row.revision?`<p>Artifact SHA-256: <code>${e(row.artifact_sha256)}</code></p>`:''}${files.length?`<details><summary>${files.length} selected ${files.length===1?'file':'files'}</summary><ul>${files.map(file=>`<li><code>${e(file)}</code></li>`).join('')}</ul></details>`:'<p>Selected file inventory not recorded.</p>'}${row.profile?`<p>${link('Download the recorded profile','/search/data/'+row.profile.file)}</p><details><summary>Profile identity</summary><p>Compressed profile SHA-256: <code>${e(row.profile.sha256)}</code></p></details>`:''}`);
 const neighborSection=neighbors.length?section('Closest indexed graph structures',`<p>Format-normalized neighborhood similarity in snapshot <code>${e(snapshot)}</code>. Models with different tasks can share graph structure. These scores do not establish ancestry, weight agreement or license inheritance.</p><ul class="model-neighbors">${neighbors.map(n=>`<li>${link(n.title,n.href)} <strong>${n.score.toFixed(1)}%</strong><p class="model-neighbor-task">${e(n.tasks)}</p></li>`).join('')}</ul>`):'';
 const relatedSection=related.length?section('Explore related records',`<p>Discovery links grouped by recorded metadata. This grouping is not a structural similarity or ancestry assessment.</p><ul>${related.map(n=>`<li>${link(n.title+(n.variant?' · '+n.variant:''),n.href)} — ${e(n.basis)}</li>`).join('')}</ul>`):'';
 const sources=section('Source and interpretation',`<ul><li>${link('Recorded publisher source',row.source||`https://huggingface.co/${row.title}/tree/${row.revision}`)}</li>${row.license_source?`<li>${link('License declaration source',row.license_source)}</li>`:''}</ul><p>License and declared task are publisher statements. An inferred task is a shape-based discovery hint. This page describes the inspected artifacts; it does not report measured accuracy or runtime performance.</p>${row.bom?'':'<p>A downloadable BOM is not recorded for this inspection. '+link('Inspect a local file to create a BOM','/')+'.</p>'}`);
 const variants=row.variants?.length>1?section('Files in this repository',`<ul>${row.variants.map(v=>`<li>${v.id===row.id?`<strong aria-current="page">${e(v.variant||v.title)} · Current file</strong>`:link(v.variant||v.title,v.href)} · ${e(modelSize(v.facts?.bytes))} · ${e(v.facts?.dtypes?.join(' / '))}${v.id!==row.id&&v.structure&&row.structure?' · '+link('Compare with this file','/search/#model='+encodeURIComponent(row.id)+'&compare='+encodeURIComponent(v.id)+'&metric='+(view.graph?'skeleton':'tensor')):''}</li>`).join('')}</ul>`):'';
 const body=`<p class="eyebrow">${e(format)} · public artifact evidence</p><h1>${e(row.title)}${row.variant?` <small>${e(row.variant)}</small>`:''}</h1>${!view.indexable?'<p class="model-metadata-label">Metadata only · tensor inventory not recorded</p>':''}<p class="model-scope">${e(view.scope)}</p>${facts}<nav class="model-actions" aria-label="Model actions">${actions}</nav>${variants}${tasks?section('Task evidence',`<ul>${tasks}</ul>`):''}${evidenceSections(row,{e,link,section})}${inventory}${scope}${neighborSection}${relatedSection}${sources}`;
 return {url,indexable:view.indexable,html:shell({title,description,url,body,indexable:view.indexable})};
}
export async function modelPageRecords(root,discovery,index) {
 const published=await publishedInspections(root),loadInspection=await inspectionFactsLoader(),indexed=new Map(index.models.map(m=>[m.id,m])),rows=[];
 for(const source of discovery.entries.filter(r=>r.kind==='model')){
  const row={...source},record=indexed.get(row.id);
  if(record){
   if(record.repository!==row.title||record.revision!==row.revision)throw Error('Model identity mismatch');
   if(!new RegExp('^profiles/[a-zA-Z0-9._-]+[.]json[.]gz$').test(record.profile.file))throw Error('Invalid profile path');
   const bytes=await readFile(path.join(root,'web/search/data',record.profile.file));
   if(createHash('sha256').update(bytes).digest('hex')!==record.profile.sha256)throw Error('Model profile digest mismatch');
   const decoded=gunzipSync(bytes,{maxOutputLength:128*1024*1024});
   if(createHash('sha256').update(decoded).digest('hex')!==record.profile.decoded_sha256)throw Error('Model profile decoded digest mismatch');
   const profile=JSON.parse(decoded);
   if(profile.identity.id!==record.id||profile.identity.repository!==row.title||profile.identity.revision!==row.revision||profile.identity.artifact_sha256!==record.artifact_sha256)throw Error('Model profile identity mismatch');
   row.insights=graphInsights(profile.graph);
   row.selected_files=profile.scope.selected_files||[];row.inspection_scope=profile.scope.structure;
   row.profile=record.profile;row.license_source=record.license_url;
  }else{
   const observed=await loadInspection({repository:row.title,revision:row.revision});
   if(observed)row.selected_files=observed.files;
  }
  if(row.selected_files&&row.selected_files.length!==row.facts.file_count)throw Error('File coverage mismatch');
  row.inspection=inspectionSummary(published,row);
  if(row.inspection){row.bom ||= row.inspection.bom;row.evidence ||= row.inspection.href;}
  rows.push(row);
 }
 return rows;
}
export async function buildModelPages({root,dist}) {
 const discovery=JSON.parse(await readFile(path.join(root,'web/data/discovery.json'),'utf8'));
 const publication=JSON.parse(await readFile(path.join(root,'config/library-bom-publication.v1.json'),'utf8'));
 const lastmod=[discovery.search_snapshot.slice(0,10),publication.timestamp.slice(0,10)].sort().at(-1);
 const paths=new Set();
 const catalog=JSON.parse(await readFile(path.join(root,'web/search/data/catalog.json'),'utf8'));
 if(discovery.search_snapshot!==catalog.snapshot)throw Error('Discovery and Search snapshots differ');
 const bytes=await readFile(path.join(root,'web/search/data',catalog.index.file));
 if(createHash('sha256').update(bytes).digest('hex')!==catalog.index.sha256)throw Error('Search index digest mismatch');
 const index=JSON.parse(gunzipSync(bytes)),rows=await modelPageRecords(root,discovery,index),byId=new Map(rows.map(r=>[r.id,r])),graphs=index.models.filter(m=>m.summary.graph),pages=[];
 for(const row of rows){
  row.variants=rows.filter(r=>r.title===row.title);
  const url=row.href||modelPagePath(row.title);if(paths.has(url)||row.href!==url)throw Error('Ambiguous model page '+url);paths.add(url);
  const graph=graphs.find(m=>m.id===row.id);
  const neighbors=graph?graphs.filter(m=>m.id!==row.id&&!(row.artifact_sha256&&m.artifact_sha256===row.artifact_sha256)).map(m=>({title:m.repository,href:byId.get(m.id)?.href||modelPagePath(m.repository),tasks:neighborTasks(byId.get(m.id)),score:compareGraphSummaries(graph.summary.graph,m.summary.graph,index.graph_corpus).operator_family_graph?.rarity_weighted_similarity})).filter(m=>Number.isFinite(m.score)&&m.score>0).sort((a,b)=>b.score-a.score||a.title.localeCompare(b.title)).slice(0,3):[];
  const taskSet=new Set((row.facts?.tasks||[]).map(t=>t.task));
  const related=neighbors.length?[]:rows.filter(r=>r.id!==row.id).map(r=>({...r,basis:r.title===row.title?'Same repository':row.facts?.declared_architecture&&JSON.stringify(r.facts?.declared_architecture)===JSON.stringify(row.facts.declared_architecture)?'Same declared architecture':r.facts?.tasks?.some(t=>taskSet.has(t.task))?'Shared recorded task':r.format===row.format?'Same file format':null})).filter(r=>r.basis).sort((a,b)=>['Same repository','Same declared architecture','Shared recorded task','Same file format'].indexOf(a.basis)-['Same repository','Same declared architecture','Shared recorded task','Same file format'].indexOf(b.basis)||a.title.localeCompare(b.title)).slice(0,3);
  const page=renderModelPage(row,{snapshot:discovery.search_snapshot,neighbors,related});
  const directory=path.join(dist,page.url.slice(1));await mkdir(directory,{recursive:true});await writeFile(path.join(directory,'index.html'),page.html);
  pages.push({url:page.url,indexable:page.indexable,lastmod});
 }
 const body=`<p class="eyebrow">Public model evidence</p><h1>Inspect the file behind the model name.</h1><p>Browse ${rows.length} recorded artifact inspections; ${index.models.length} have comparison profiles in the model map. A repository can contribute several files or a multi-file inventory. Each page identifies the inspected files, revision and available evidence. ${rows.filter(r=>modelPresentation(r).indexable).length} include tensor inventories; the remaining records contain metadata only.</p><p>${link('Search by name, format, size or task','/')} · ${link('Compare public model structures','/search/')}</p><p><a href="/request/">Paste a Hugging Face link or request a file</a> · <a href="/families/">Families</a> · <a href="/request/?view=reproduced">Recently reproduced</a> · <a href="/ledger/">Public event ledger</a></p><div id="modelDirectoryControls" hidden></div><p id="modelDirectoryStatus" role="status" aria-live="polite"></p><table class="fact-table model-directory"><thead><tr><th scope="col">Model</th><th scope="col">Format</th><th scope="col">Recorded inventory</th></tr></thead><tbody>${rows.slice().sort((a,b)=>a.title.localeCompare(b.title)).map(r=>`<tr data-format="${e(r.format)}" data-sha256="${e(r.artifact_sha256||'')}"><th scope="row">${link(r.title,r.href)}${r.variant?`<small class="model-file-variant">${e(r.variant)}</small>`:""}</th><td>${e(modelFormat(r.format))}</td><td>${e(r.facts?.dtypes?.join(' / ')||'Metadata only')}<br>${e(modelSize(r.facts?.bytes))}${r.facts?.file_count>1?` · ${r.facts.file_count} selected files`:''}</td></tr>`).join('')}</tbody></table>`;
 await mkdir(path.join(dist,'models'),{recursive:true});await writeFile(path.join(dist,'models/library-index.json'),JSON.stringify({schema:'deepbom.curated_library_index.v1',records:rows.map(row=>({id:row.id,url:'https://deepbom.org'+row.href,source:{repository:row.title,revision:row.revision,path:row.variant||row.selected_files?.[0]||null,sha256:row.artifact_sha256||null,size:row.facts?.bytes||null},status:'curated',scope:row.inspection_scope||'recorded inspection; see source page',boundary:'Archived curated inspection, not independent reproduction of every inference or verified ancestry'}))}));
 const families=new Map();for(const row of rows){const repository=row.title;const files=families.get(repository)||[];files.push({filename:row.variant||row.selected_files?.[0]||row.title,href:row.href,format:row.format,sha256:row.artifact_sha256||null});families.set(repository,files);}
 await mkdir(path.join(dist,'models'),{recursive:true});await writeFile(path.join(dist,'models/families.json'),JSON.stringify({schema:'deepbom.repository_families.v1',boundary:'Recorded repository grouping, not verified ancestry',families:[...families].map(([repository,files])=>({repository,files}))}));
 await mkdir(path.join(dist,'models'),{recursive:true});await writeFile(path.join(dist,'models/index.html'),shell({title:'AI model files, tensor inventories and BOMs',description:'Browse recorded ONNX, TFLite, GGUF and SafeTensors model evidence, source revisions and available CycloneDX BOM downloads.',url:'/models/',body}));
 console.log(`Model pages: ${pages.length} details, ${pages.filter(p=>p.indexable).length} indexable, one directory.`);
 return [{url:'/models/',indexable:true,lastmod},...pages];
}
