import {INPUT_DRIFT_LIMIT} from './input-drift.js';
import {downloadBlob} from './download.js';
import {driftDimensions,bindDriftDimensions} from './drift-dimensions.js';
import {pairedDriftAvailability,runPairedInputDrift} from './paired-input-drift.js';
import {driftOutputText,top1Text,pairedDriftContext,pairedDriftRatioText} from './drift-output.js';
import {createLiteRtRuntimeLoader} from './runtime-module-loader.js';
import {sha256Hex} from './hash.js';
export function createPairedDriftPanel() {
  const $=id=>document.getElementById('pairedDrift'+id);
  const node=(tag,text)=>{const n=document.createElement(tag);n.textContent=text;return n;};
  const runtime=createLiteRtRuntimeLoader();
  let inputs=null, controller=null, record=null, generation=0;
  const sync=()=>{$('Run').disabled=!inputs||!$('Confirm').checked||!!controller;$('Confirm').disabled=!!controller;$('Baseline').disabled=!!controller;$('Cancel').hidden=!controller;for(const n of $('Dimensions').querySelectorAll('input'))n.disabled=!!controller;};
  $('Confirm').onchange=sync;
  $('Baseline').onchange=()=>{record=null;$('Result').replaceChildren();$('Download').hidden=true;$('Status').textContent='Baseline changed. Run the paired check to update the result.';};
  $('Run').onclick=async()=>{
    if(!inputs||controller||!$('Confirm').checked)return;
    const id=++generation;controller=new AbortController();record=null;$('Result').replaceChildren();$('Download').hidden=true;sync();
    try {
      const reference={...inputs.reference,modelBytes:new Uint8Array(await inputs.reference.modelBytes.arrayBuffer())};
      const deployment={...inputs.deployment,modelBytes:new Uint8Array(await inputs.deployment.modelBytes.arrayBuffer())};
      if(id!==generation)return;
      const value=await runPairedInputDrift({reference,deployment,runtime,sha256Hex,signal:controller.signal,confirmed:true,baselineMode:$('Baseline').value,onProgress:text=>{if(id===generation)$('Status').textContent=text;}});
      if(id!==generation)return;record=value;
      $('Result').append(...pairedDriftContext(value).map(text=>node('p',text)),node('p',value.interpretation));
      for(const [label,entry] of [['Reference',value.reference],['Deployment',value.deployment]]){
        const section=node('section','');section.className='paired-drift-card';section.append(node('h4',label),node('p',driftOutputText(entry.outputs[0])),node('p',top1Text(entry.outputs[0].top1)));$('Result').append(section);
      }
      $('Result').append(node('p',`Output drift ratio for this probe only: ${pairedDriftRatioText(value)}.`),node('p',`Between-file RMS difference: ${value.output_difference.baseline.rms.toPrecision(4)} at baseline; ${value.output_difference.changed_input.rms.toPrecision(4)} after the input change. Output value units.`));
      $('Status').textContent='Paired input drift complete. Four local runs recorded.';$('Download').hidden=false;
    }catch(error){if(id===generation)$('Status').textContent=controller.signal.aborted?'Stopped. No paired result recorded.':error.message;}
    finally{if(id===generation){controller=null;sync();}}
  };
  $('Cancel').onclick=()=>{controller?.abort();$('Status').textContent='Stopping after the current runtime operation…';};
  $('Download').onclick=()=>{if(record)downloadBlob('deepbom-paired-input-drift.json',new Blob([JSON.stringify(record,null,2)],{type:'application/json'}),window.frameElement?.ownerDocument||document);};
  function reset(){generation++;controller?.abort();controller=null;inputs=null;record=null;$('').hidden=true;$('Confirm').checked=false;$('Result').replaceChildren();$('Status').textContent='';$('Download').hidden=true;sync();}
  return {reset,getResult:()=>record,prepare(analyses,referenceFile,deploymentFile){
    reset();$('').hidden=false;$('Dimensions').replaceChildren();
    const fields=new Map();
    for(const [role,analysis] of Object.entries(analyses))for(const d of driftDimensions(analysis)){
      const key=d.parameter||`${role}:${d.name}:${d.axis}`;
      if(fields.has(key))continue;
      const label=node('label',`${d.parameter||role+': '+d.name+' axis '+d.axis} · explicit input dimension `),input=node('input','');
      input.type='number';input.min='1';input.max=String(INPUT_DRIFT_LIMIT);input.step='1';input.inputMode='numeric';input.placeholder='Required';
      if(d.axis===0&&d.parameter)input.value='1';
      label.append(input);$('Dimensions').append(label);fields.set(key,{...d,input,role});
    }
    const update=()=>{
      record=null;inputs=null;$('Status').textContent='';$('Result').replaceChildren();$('Download').hidden=true;$('Confirm').checked=false;
      const bound=Object.fromEntries(Object.entries(analyses).map(([role,a])=>[role,bindDriftDimensions(a,[...fields.values()].filter(d=>(d.parameter||d.role===role)&&d.input.validity.valid&&d.input.value).map(d=>({...d,value:Number(d.input.value)})))]));
      const missing=Object.entries(bound).flatMap(([role,a])=>driftDimensions(a).map(d=>`${role}: ${d.parameter||d.name+' axis '+d.axis}`));
      const availability=pairedDriftAvailability(bound.reference,bound.deployment);
      $('Note').textContent=missing.length?'Set the remaining input dimensions: '+missing.join(', ')+'. Values are explicit probe assumptions and will be saved in the record.':availability.reason+(availability.input_domain?` Synthetic range [${availability.input_domain.realRange.join(', ')}], minimum change ${availability.input_domain.realStep}; ${availability.input_domain.basis==='generic_synthetic_fallback'?'generic fallback, input range unknown':'quantizer representation bounds, preprocessing unverified'}.`:'');
      $('Binding').hidden=!availability.ready;$('Run').hidden=false;
      if(availability.ready)inputs={reference:{analysis:bound.reference,modelBytes:referenceFile},deployment:{analysis:bound.deployment,modelBytes:deploymentFile}};
      sync();
    };
    for(const d of fields.values())d.input.oninput=update;
    update();
  }};
}
