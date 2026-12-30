import {setArtifactEntryPhase} from './artifact-entry.js';

let selectionRevision=0;
export const beginArtifactSelection=()=>++selectionRevision;
export const isCurrentArtifactSelection=revision=>revision===selectionRevision;
const isPackage=files=>files.some(f=>/(^|[\\/])Manifest\.json$|\.safetensors\.index\.json$/i.test(f.webkitRelativePath||f.name))||files.some(f=>/\.safetensors$/i.test(f.name))&&files.some(f=>/(^|[\\/])config\.json$/i.test(f.webkitRelativePath||f.name));

export async function stageModelSelection(files,{model,bundle,data}){
 if(!files.length)return false;
 if(isPackage(files))return bundle(files);
 const roots=files.filter(f=>/\.(onnx|tflite|gguf|safetensors|mlmodel|pte)$/i.test(f.name));
 const file=roots.find(f=>/\.pte$/i.test(f.name))||roots.find(f=>/\.onnx$/i.test(f.name))||roots[0]||files[0];
 if(!await model(file))return false;
 const sidecars=files.filter(f=>f!==file&&(!/\.pte$/i.test(file.name)||/\.ptd$/i.test(f.name)));
 return /\.(onnx|pte)$/i.test(file.name)&&sidecars.length?data(sidecars):true;
}

export function mountPairedFileEntry(openComparison,doc=document,prepare=()=>{}){
 const input=doc.getElementById('fileInput'),entry=doc.getElementById('artifactEntry'),run=doc.getElementById('runAudit');
 if(!input||input.dataset.pairEntry)return;input.dataset.pairEntry='true';input.multiple=true;
 let pair=null,selected=[],comparisonOptions={};
 const card=doc.createElement('section');card.className='entry-pair';card.hidden=true;card.setAttribute('aria-label','Selected comparison files');
 const files=doc.createElement('dl'),swap=doc.createElement('button');swap.type='button';swap.textContent='Swap reference and deployment';card.append(files,swap);entry.prepend(card);
 const clear=()=>{pair=null;card.hidden=true;delete entry.dataset.pair;};
 const show=()=>{
  setArtifactEntryPhase('ready',{file:pair[1],message:'Check the reference and deployment roles, then analyze. Files stay local.'});entry.dataset.pair='true';card.hidden=false;files.replaceChildren();
  for(const [i,role]of ['Reference','Deployment'].entries()){const label=doc.createElement('dt'),name=doc.createElement('dd');label.textContent=role;name.textContent=pair[i].name;const remove=doc.createElement('button');remove.type='button';remove.textContent='×';remove.setAttribute('aria-label','Remove '+role.toLowerCase()+' model');remove.onclick=()=>stage([pair[1-i]]);name.append(remove);files.append(label,name);}
  run.textContent='Analyze & compare';run.disabled=false;doc.getElementById('workflowConsole').hidden=true;doc.getElementById('modelPlan').hidden=true;
 };
 const stage=list=>{delete input.dataset.append;const data=new DataTransfer();list.forEach(f=>data.items.add(f));input.files=data.files;input.dispatchEvent(new Event('change',{bubbles:true}));};
 entry.addEventListener('artifact-file',event=>{if(!selected.includes(event.detail)){clear();selected=event.detail?[event.detail]:[];}});
 doc.getElementById('changeModelFile').onclick=()=>{selected=[];clear();prepare(null);doc.getElementById('modelNameSearch').focus();};
 swap.onclick=()=>stage([...pair].reverse());
 entry.addEventListener('comparison-pair-swap',event=>{if(!pair||run.disabled)return;event.preventDefault();stage([...pair].reverse());});
 const receive=event=>{
  let incoming=[...(event.type==='drop'?event.dataTransfer?.files||[]:input.files||[])];if(!incoming.length)return;
  if(entry.dataset.phase==='running'){event.preventDefault();event.stopImmediatePropagation();return;}
  if(input.dataset.append==='true'||event.type==='drop'&&event.target.closest('#artifactEntry'))incoming=[...selected,...incoming];
  delete input.dataset.append;selected=incoming;comparisonOptions={};clear();
  if(event.type==='change'){const data=new DataTransfer();selected.forEach(f=>data.items.add(f));input.files=data.files;}
  const roots=selected.filter(f=>/\.(onnx|tflite|gguf|safetensors|mlmodel|pte|pb|h5|hdf5|keras|pt2|pt|pth|ckpt)$/i.test(f.name));
  if(roots.length<2||isPackage(selected))return;
  event.preventDefault();event.stopImmediatePropagation();input.value='';doc.getElementById('dropzone').classList.remove('dragging');
  const error=roots.length!==selected.length?'Select two standalone model files, or a complete package with its manifest or index.':roots.length!==2?'Choose one model to inspect, or exactly two models to compare.':roots.some(f=>/[-_]\d{5}-of-\d{5}/.test(f.name))?'These look like weight shards. Choose the complete model package with its index using More input options.':roots.some(f=>! /\.(onnx|tflite|gguf|safetensors)$/i.test(f.name))?'Two-file comparison supports ONNX, TFLite, GGUF and SafeTensors. Inspect other formats one at a time.':roots.some(f=>!f.size||f.size>512*1024*1024)?'Choose nonempty comparison files up to 512 MiB each. Use the CLI for larger models.':null;
  prepare(roots[1],error);
  if(error){setArtifactEntryPhase('unavailable',{message:error});run.disabled=true;return;}
  pair=roots;show();run.focus({preventScroll:true});
 };
 input.addEventListener('change',receive,{capture:true});doc.getElementById('dropzone').addEventListener('drop',receive,{capture:true});
 entry.addEventListener('comparison-example',event=>{if(entry.dataset.phase==='running')return;event.preventDefault();stage(event.detail.files);comparisonOptions={method:event.detail.method,changeScope:event.detail.changeScope,example:event.detail.example};});
 run.addEventListener('click',event=>{if(!pair)return;event.preventDefault();event.stopImmediatePropagation();openComparison(pair[1],{referenceFile:pair[0],comparisonOptions});},{capture:true});
 new MutationObserver(()=>{if(pair&&['empty','preparing','unavailable'].includes(entry.dataset.phase))clear();}).observe(entry,{attributes:true,attributeFilter:['data-phase']});
 return ()=>pair?.[1]||null;
}
