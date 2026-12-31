import {discoverHuggingFace,parseHuggingFaceInput} from './huggingface-input.js';
import {mountPublicPairDownload} from './public-pair-download.js';
import {openLocalWeightComparison} from './workspace-comparison.js';
if(typeof document!=='undefined'){
 const $=id=>document.getElementById(id),params=new URLSearchParams(location.search);let dispose,epoch=0;
 $('pair-a').value=params.get('a')||'';$('pair-b').value=params.get('b')||'';
 const selection=document.createElement('div');selection.id='pair-file-selection';$('pair-download').before(selection);
 for(const id of ['pair-a','pair-b'])$(id).oninput=()=>{epoch++;dispose?.();selection.replaceChildren();$('pair-download').replaceChildren();};
 $('pair-form').onsubmit=async event=>{
  event.preventDefault();dispose?.();selection.replaceChildren();$('pair-download').replaceChildren();const n=++epoch;
  $('pair-status').textContent='Resolving both public repositories…';
  try{
   const inputs=[$('pair-a').value,$('pair-b').value];inputs.forEach(parseHuggingFaceInput);
   const catalogs=await Promise.all(inputs.map(value=>discoverHuggingFace(value)));if(n!==epoch)return;
   const choices=[];
   const prepare=()=>{
    if(n!==epoch)return;dispose?.();$('pair-download').replaceChildren();
    const files=catalogs.map((c,i)=>c.files.find(f=>f.path===choices[i].value));
    if(files.some(f=>!f)){ $('pair-status').textContent='Choose specific files for the reference and candidate. Repository metadata does not prove ancestry.';return;}
    if(files.some(f=>!f.sha256||!f.size)){ $('pair-status').textContent='Each file needs a publisher SHA-256 and size. Use local files when these are unavailable.';return;}
    const models=catalogs.map((c,i)=>({evidence:{source_descriptor:{access:'anonymous_public',artifact_sha256:files[i].sha256,size_bytes:files[i].size,repository:c.repository,revision:c.revision,path:files[i].path}}}));
    dispose=mountPublicPairDownload($('pair-download'),models,(referenceFile,file)=>openLocalWeightComparison(file,{referenceFile}),text=>$('pair-status').textContent=text);
    $('pair-status').textContent='Review the exact files and download size, then start when ready.';
   };
   for(const [i,c]of catalogs.entries()){
    if(c.gated||c.private)throw Error('Only ungated public repositories are supported. Use local files for restricted sources.');
    const label=document.createElement('label'),select=document.createElement('select');select.id='pair-'+(i?'b':'a')+'-file';label.htmlFor=select.id;label.textContent=(i?'Candidate':'Reference')+' file · '+c.repository;select.add(new Option('Choose an exact file',''));
    for(const f of c.files)select.add(new Option(f.path,f.path));select.value=c.selected||'';choices.push(select);select.onchange=prepare;label.append(select);selection.append(label);
   }
   prepare();
  }catch(error){if(n===epoch){selection.replaceChildren();$('pair-status').textContent=error.message;}}
 };
}
