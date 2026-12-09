const $=id=>document.getElementById(id),el=(tag,value)=>{const n=document.createElement(tag);if(value!=null)n.textContent=String(value);return n;};
let worker=null,receipt=null,offset=0,pending=null,sequence=0;
const status=(text,error=false)=>{$('lineageStatus').textContent=text;$('lineageStatus').dataset.error=String(error);};
function available(busy=false){$('lineageRun').disabled=busy||!$('lineageBaseline').files.length||!$('lineageCandidate').files.length;$('lineageCancel').hidden=!busy;$('lineageBom').disabled=busy||!receipt;$('lineageReceipt').disabled=busy||!receipt;for(const id of ['lineageBaseline','lineageCandidate','lineageMethod','lineageBiasMethod','lineageFold','lineageDeclaration','lineageMapping','lineageControls'])$(id).disabled=busy;}
function clear(){receipt=null;offset=0;$('lineageResult').hidden=true;$('lineageRows').replaceChildren();$('lineageGraph').replaceChildren();available();status('Select a reference model and a candidate. Verification reads all supported paired weights.');}
function startWorker(){
  worker?.terminate();worker=new Worker(new URL('./lineage-worker.js',import.meta.url),{type:'module',name:'deepbom-weight-lineage'});
  worker.onmessage=({data})=>{
    if(!pending||data.id!==pending.id)return;
    if(data.progress){status(data.progress);return;}
    const {resolve,reject,timer}=pending;pending=null;clearTimeout(timer);
    if(data.error)reject(Error(data.error));else resolve(data.result);
  };
  worker.onerror=e=>{if(pending){clearTimeout(pending.timer);pending.reject(Error(e.message||'Lineage worker failed.'));pending=null;}};
}
function request(payload){if(!worker)startWorker();return new Promise((resolve,reject)=>{const id=++sequence;pending={id,resolve,reject,timer:setTimeout(()=>{worker.terminate();worker=null;pending=null;reject(Error('Verification exceeded 5 minutes. Use the CLI for this artifact.'));},300000)};worker.postMessage({id,...payload});});}
function download(blob,name){const url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);}
function render(){
  const filter=$('lineageFilter').value,rows=receipt.tensors.filter(r=>!filter||r.status===filter);
  $('lineageRows').replaceChildren(...rows.slice(offset,offset+100).map(r=>{
    const tr=el('tr');tr.append(el('td',r.baseline||'No reference match'),el('td',r.candidate),el('td',r.status.replaceAll('_',' ')),
      el('td',r.compared_value_count||'0'),el('td',r.maximum_error_steps==null?'—':r.maximum_error_steps.toPrecision(6)),el('td',r.numerical_similarity?.cosine==null?'Not assessed':r.numerical_similarity.cosine.toPrecision(6)),el('td',r.numerical_similarity?.observed||'Not assessed'),el('td',[r.reason||r.transformation?.kind||r.matching_basis,...(r.arithmetic_diagnostics||[]).filter(d=>d.status==='match').map(d=>'All values match alternative '+d.method),...(r.quantization?.contract_cautions||[]).map(d=>'Schema caution: '+d.reason)].join(' · ')));return tr;
  }));
  $('lineagePage').textContent=rows.length?(offset+1)+'–'+Math.min(offset+100,rows.length)+' of '+rows.length:'No tensor rows';
  $('lineagePrevious').disabled=offset===0;$('lineageNext').disabled=offset+100>=rows.length;
}
function graph(){
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 720 130');svg.setAttribute('role','img');svg.setAttribute('aria-label','Reference to candidate numerical consistency evidence, without historical ancestry assertion');
  const add=(tag,attributes,text)=>{const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attributes))n.setAttribute(k,v);if(text)n.textContent=text;svg.append(n);};
  add('line',{x1:230,y1:62,x2:490,y2:62,stroke:'currentColor','stroke-dasharray':'6 5'});
  for(const [x,identity,title] of [[0,receipt.baseline,'Reference'],[490,receipt.candidate,'Candidate']]){add('rect',{x:x+2,y:22,width:225,height:80,rx:10,fill:'none',stroke:'currentColor'});add('text',{x:x+15,y:48,'font-size':14},title);add('text',{x:x+15,y:72,'font-size':12},identity.sha256.slice(0,24)+'…');}
  add('text',{x:360,y:42,'text-anchor':'middle','font-size':12},receipt.status+' under hypothesis');add('text',{x:360,y:91,'text-anchor':'middle','font-size':11},'Historical derivation not established');
  $('lineageGraph').replaceChildren(svg);
}
$('lineageRun').onclick=async()=>{
  receipt=null;$('lineageResult').hidden=true;available(true);status('Preparing local weight verification…');
  try{
    receipt=await request({operation:'verify',baseline:$('lineageBaseline').files[0],candidate:$('lineageCandidate').files[0],method:$('lineageMethod').value,biasMethod:$('lineageBiasMethod').value||null,foldBatchNorm:$('lineageFold').checked,declarationFile:$('lineageDeclaration').files[0],mappingFile:$('lineageMapping').files[0],controlsFile:$('lineageControls').files[0]});
    const c=receipt.coverage;$('lineageResult').hidden=false;$('lineageConclusion').textContent=receipt.status+' · '+c.matched+' match · '+c.out_of_bound+' out of bound · '+c.unmatched+' unmatched · '+c.not_assessed+' not assessed';
    $('lineageCoverage').textContent=(receipt.parameter_coverage?Object.entries(receipt.parameter_coverage).map(([role,v])=>`${role}: ${v.matched}/${v.total} matched`).join(' · ')+'. ':'')+c.compared_values+' values compared under '+receipt.hypothesis.method+(receipt.hypothesis.bias_method?' (bias: '+receipt.hypothesis.bias_method+')':'')+'. '+c.unmatched_baseline.length+' reference tensors remain unmatched. '+c.other_tensor_scopes.length+' nested/other tensor scopes are outside this version. SHA-256 receipt: '+receipt.receipt_sha256;
    $('lineageStructure').textContent=receipt.structural_comparison?.status==='assessed'?JSON.stringify(receipt.structural_comparison.correspondence,null,2):'Serialized graph comparison not available for this format.';
    $('lineageDeclarationResult').textContent=receipt.declaration?receipt.declaration.status+' · source SHA-256 '+receipt.declaration.source.sha256:'No publisher declaration supplied. This comparison tests the two selected files.';
    $('lineageControlResult').textContent=receipt.control_comparison?JSON.stringify(receipt.control_comparison,null,2):'No labelled control receipts supplied.';
    $('lineageRegions').textContent=(receipt.weight_regions?.regions||[]).map(r=>`Rows ${r.start+1}–${r.end+1}: ${r.observed.replaceAll('_',' ')} (${r.tensor_count} tensors)`).join('\n');
    $('lineageFilter').value='';offset=0;render();graph();status('Verification complete. Download the full receipt or an Extended BOM. Your model files remain local.');
  }catch(e){status(e.message,true);}finally{available();}
};
$('lineageCancel').onclick=()=>{worker?.terminate();worker=null;if(pending){clearTimeout(pending.timer);pending.reject(Error('Verification cancelled.'));pending=null;}};
for(const id of ['lineageBaseline','lineageCandidate','lineageMethod','lineageBiasMethod','lineageFold','lineageDeclaration','lineageMapping','lineageControls'])$(id).onchange=clear;
$('lineageFilter').onchange=()=>{offset=0;render();};
$('lineagePrevious').onclick=()=>{offset=Math.max(0,offset-100);render();};$('lineageNext').onclick=()=>{offset+=100;render();};
$('lineageReceipt').onclick=()=>{if(receipt)download(new Blob([JSON.stringify(receipt,null,2)],{type:'application/json'}),'deepbom-weight-lineage.json');};
$('lineageBom').onclick=async()=>{if(!receipt)return;available(true);status('Building the standard-compliant Extended BOM locally…');try{download(await request({operation:'export',format:$('lineageBomFormat').value}),'deepbom-lineage.'+$('lineageBomFormat').value+'.json');status('BOM downloaded with the complete lineage receipt and candidate analysis.');}catch(e){status(e.message,true);}finally{available();}};
available();

$('lineageSearch').onclick=()=>{if(receipt)window.dispatchEvent(new CustomEvent('deepbom-lineage-search',{detail:{file:$('lineageCandidate').files[0],receipt}}));};
