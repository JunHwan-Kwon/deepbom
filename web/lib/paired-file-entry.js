import {setArtifactEntryPhase} from './artifact-entry.js';

// Two model roots are a comparison; package members and external data stay on
// the existing bundle path. Selection order is explicit, never inferred lineage.
export function mountPairedFileEntry(openComparison,doc=document){
 const input=doc.getElementById('fileInput'),entry=doc.getElementById('artifactEntry'),run=doc.getElementById('runAudit');
 if(!input||input.dataset.pairEntry)return;input.dataset.pairEntry='true';input.multiple=true;
 let pair=null;
 const card=doc.createElement('section');card.className='entry-pair';card.hidden=true;card.setAttribute('aria-label','Selected comparison files');
 const files=doc.createElement('dl'),swap=doc.createElement('button');swap.type='button';swap.textContent='Swap reference and deployment';card.append(files,swap);entry.append(card);
 const clear=()=>{pair=null;card.hidden=true;delete entry.dataset.pair;};
 const show=()=>{
  setArtifactEntryPhase('ready',{message:'Two files ready. Check their roles, then analyze and compare. Files stay in your browser.'});entry.dataset.pair='true';card.hidden=false;files.replaceChildren();
  for(const [i,role]of ['Reference','Deployment'].entries()){const label=doc.createElement('dt'),name=doc.createElement('dd');label.textContent=role;name.textContent=pair[i].name;files.append(label,name);}
  run.textContent='Analyze and compare';run.disabled=false;doc.getElementById('workflowConsole').hidden=true;doc.getElementById('modelPlan').hidden=true;
 };
 swap.onclick=()=>{pair.reverse();show();};
 const receive=event=>{
  const selected=[...(event.type==='drop'?event.dataTransfer?.files||[]:input.files||[])];if(!selected.length)return;
  if(doc.body.dataset.workflowState==='running')return;
  clear();
  const roots=selected.filter(f=>/\.(onnx|tflite|gguf|safetensors|mlmodel|pte|pb|h5|hdf5|keras|pt2|pt|pth|ckpt)$/i.test(f.name));
  if(roots.length<2||roots.length!==selected.length)return;
  event.preventDefault();event.stopImmediatePropagation();input.value='';doc.getElementById('dropzone').classList.remove('dragging');
  let error=roots.length!==2?'Choose one model to inspect, or exactly two models to compare.':roots.some(f=>/[-_]\d{5}-of-\d{5}/.test(f.name))?'These look like weight shards. Choose the complete model package with its index using More input options.':roots.some(f=>! /\.(onnx|tflite|gguf|safetensors)$/i.test(f.name))?'Two-file comparison supports ONNX, TFLite, GGUF and SafeTensors. Inspect other formats one at a time.':roots.some(f=>!f.size||f.size>512*1024*1024)?'Choose nonempty comparison files up to 512 MiB each. Use the CLI for larger models.':null;
  if(error){setArtifactEntryPhase('unavailable',{message:error});run.disabled=true;return;}
  pair=roots;show();run.focus({preventScroll:true});
 };
 input.addEventListener('change',receive,{capture:true});doc.getElementById('dropzone').addEventListener('drop',receive,{capture:true});
 run.addEventListener('click',event=>{if(!pair)return;event.preventDefault();event.stopImmediatePropagation();openComparison(pair[1],{referenceFile:pair[0]});},{capture:true});
 // Samples and new single-file preparations restore the single-file surface.
 new MutationObserver(()=>{if(pair&&entry.dataset.phase!=='ready')clear();}).observe(entry,{attributes:true,attributeFilter:['data-phase']});
 return ()=>pair?.[1]||null;
}
