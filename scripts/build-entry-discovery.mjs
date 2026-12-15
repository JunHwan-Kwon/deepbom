import {readFile,writeFile,mkdir,stat} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import {DOCUMENTATION_PAGES} from '../web/guides/docs-catalog.js';
const json=async p=>JSON.parse(await readFile(p,'utf8'));
const catalog=await json('web/search/data/catalog.json');
const index=JSON.parse(gunzipSync(await readFile(`web/search/data/${catalog.index.file}`)));
const inspection=await json('web/evaluate/models/inspection-progress.json');
const variants=await json('evidence/models/variants/2026-12-08-full-analysis/catalog.json');
const key=m=>`${m.repository}@${m.revision}`;
const downloads=new Map(variants.models.map(m=>[key(m),m.downloads.standard['cyclonedx-1.7'].url]));
const raw='https://raw.githubusercontent.com/JunHwan-Kwon/deepbom/main/';
const evidence=m=>`/evaluate/models/?q=${encodeURIComponent(m.repository)}&revision=${encodeURIComponent(m.revision)}`;
const models=index.models.map(m=>({id:m.id,title:m.repository,revision:m.revision,format:m.format||'weights',kind:'model',description:m.task||'Public model artifact',structure:`/search/#model=${encodeURIComponent(m.id)}`,bom:m.format&&m.evidence.bom_directory?`${raw}${m.evidence.bom_directory}/cyclonedx-1.7.standard.json`:downloads.get(key(m))||null,evidence: m.evidence.observation_path?raw+m.evidence.observation_path:inspection.models.some(row=>key(row)===key(m))?evidence(m):`/search/#model=${encodeURIComponent(m.id)}`}));
const seen=new Set(index.models.map(key));
for(const m of inspection.models)if(!seen.has(key(m)))models.push({id:key(m),title:m.repository,revision:m.revision,kind:'model',format:'weights',description:'Recorded model inspection',structure:null,bom:downloads.get(key(m))||null,evidence:evidence(m)});
const document={schema:'deepbom.entry_discovery.v1',search_snapshot:catalog.snapshot,search_artifacts:index.models.length,inspection_snapshot:inspection.captured_at,inspection_models:inspection.models.length,entries:[...models,...DOCUMENTATION_PAGES.map(m=>({id:m.path,title:m.title,kind:'guide',description:m.description,keywords:m.keywords,href:m.path}))]};
await mkdir('web/data',{recursive:true});
const output='web/data/discovery.json',bytes=JSON.stringify(document)+'\n';
if(process.argv.includes('--check')){if(await readFile(output,'utf8')!==bytes)throw Error('Run node scripts/build-entry-discovery.mjs to refresh the public entry index.');}
else await writeFile(output,bytes);
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
const rows=inspection.models.slice(0,6).map(m=>`<tr><td>${esc(m.repository)}<small>Revision ${esc(m.revision.slice(0,12))}</small></td><td>${m.payload_status==='complete'?'Whole-file checks':m.listed_status==='structure_verified'?'Structure checks':'Selected artifact checks'}</td><td>${m.completed_files??0}/${m.planned_files??0} selected weight files scanned</td><td><a href="${esc(evidence(m))}">Inspection details</a>${downloads.has(key(m))?` · <a href="${esc(downloads.get(key(m)))}">CycloneDX Standard BOM</a>`:''}</td></tr>`).join('\n');
const path='web/evaluate/models/index.html',html=await readFile(path,'utf8');
const next=html.replace(/<tbody id="modelRows">[\s\S]*?<\/tbody>/,`<tbody id="modelRows">${rows}</tbody>`);
if(process.argv.includes('--check')){if(html!==next)throw Error('Recorded model fallback rows are stale.');}else await writeFile(path,next);
console.log(`Entry discovery: ${models.length} artifact/inspection entries, ${DOCUMENTATION_PAGES.length} guides; no model downloads.`);

for (const [file,id,copy] of [
 ['web/search/index.html','catalogScope',`Search indexes ${index.models.length} public artifact profiles, including separate formats and revisions (${catalog.snapshot}). Evaluate lists ${inspection.models.length} named model inspections, last captured ${inspection.captured_at.slice(0,10)}; the counts describe different scopes.`],
 ['web/evaluate/models/index.html','inspectionSnapshot',`Latest inspection list: ${inspection.captured_at.slice(0,10)} · ${inspection.models.length} named models. The downloadable baseline is dated 2026-12-08. “Current” refers to this recorded list, not a live scan.`],
]) {
 const before=await readFile(file,'utf8'),after=before.replace(new RegExp(`(<p id="${id}"[^>]*>)[\\s\\S]*?</p>`),(_m,open)=>`${open}${esc(copy)}</p>`);
 if(before===after&&!before.includes(esc(copy)))throw Error(`Missing ${id} placeholder`);
 if(process.argv.includes('--check')){if(before!==after)throw Error(`${file} scope description is stale.`);}else await writeFile(file,after);
}

const standards=['cyclonedx-1.7','spdx-2.3','spdx-3.0.1'],contents=['standard','extended'],directories={};
for(const directory of [...new Set(inspection.models.map(m=>m.bom_directory).filter(Boolean))]) {
  if(!/^evidence\/models\/[a-zA-Z0-9_./-]+$/.test(directory)||directory.split('/').includes('..'))throw Error('Invalid BOM directory');
  directories[directory]=await Promise.all(contents.map(kind=>Promise.all(standards.map(async standard=>{
    const file=await stat(`${directory}/${standard}.${kind}.json`);if(!file.isFile())throw Error('Missing BOM file');return file.size;
  }))));
}
const sizesPath='web/data/bom-sizes.json',sizes=JSON.stringify({schema:'deepbom.bom_download_sizes.v1',standards,contents,directories})+'\n';
if(process.argv.includes('--check')){if(await readFile(sizesPath,'utf8')!==sizes)throw Error('Recorded BOM byte sizes are stale.');}else await writeFile(sizesPath,sizes);
