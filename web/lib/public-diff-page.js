import {discoverHuggingFace,parseHuggingFaceInput} from './huggingface-input.js';
import {mountPublicPairDownload} from './public-pair-download.js';
import {openLocalWeightComparison} from './workspace-comparison.js';
if(typeof document!=='undefined'){
const $=id=>document.getElementById(id),params=new URLSearchParams(location.search);let dispose,epoch=0;
$('pair-a').value=params.get('a')||'';$('pair-b').value=params.get('b')||'';
for(const id of ['pair-a','pair-b'])$(id).oninput=()=>{epoch++;dispose?.();$('pair-download').replaceChildren();};
$('pair-form').onsubmit=async event=>{event.preventDefault();dispose?.();$('pair-download').replaceChildren();const n=++epoch;$('pair-status').textContent='Resolving both public files…';try{const inputs=[$('pair-a').value,$('pair-b').value];inputs.forEach(value=>{if(!parseHuggingFaceInput(value).file)throw Error('Choose specific file links; a repository can contain several artifacts.');});const catalogs=await Promise.all(inputs.map(value=>discoverHuggingFace(value)));if(n!==epoch)return;const models=catalogs.map(c=>{const f=c.files.find(f=>f.path===c.selected);if(c.gated||c.private||!f?.sha256||!f?.size)throw Error('Each ungated public file must have a publisher SHA-256 and size. Select local files when these are unavailable.');return {evidence:{source_descriptor:{access:'anonymous_public',artifact_sha256:f.sha256,size_bytes:f.size,repository:c.repository,revision:c.revision,path:f.path}}};});dispose=mountPublicPairDownload($('pair-download'),models,(referenceFile,file)=>openLocalWeightComparison(file,{referenceFile}),text=>$('pair-status').textContent=text);$('pair-status').textContent='Review the exact download size and start when ready.';}catch(e){if(n===epoch)$('pair-status').textContent=e.message;}};
}
