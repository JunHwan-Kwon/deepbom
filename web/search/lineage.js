import {attachReviewerDownload} from "/web/lib/reviewer-download.js";
import {changeSummaryMarkup} from '/web/lib/comparison-changes.js';
import {mountFilePickers} from '/web/lib/file-picker.js';
import {mountWebMcp} from '/web/lib/webmcp.js';
import {publishBrowserWorkspace} from '/web/lib/browser-workspace.js';
import {buildLineageChatSummary, lineageReasons} from '/web/lib/lineage-chat-summary.js';
import {downloadBlob} from '/web/lib/download.js';
import {createPairedDriftPanel} from '/web/lib/paired-input-drift-panel.js';
import {conversionReviewMarkup,conversionReviewDocument,procedureResultsMarkup} from '/web/lib/conversion-review.js';
import {procedureLabel,procedureWarning,procedureBlocked,preferredProcedureIndex} from '/web/lib/comparison-procedures.js';
import {artifactFailure} from '/web/lib/artifact-error.js';
import {LINEAGE_METHODS} from '/web/lib/lineage-profiles.js';
import {summarizeWeightLineage} from '/web/lib/weight-lineage-summary.js';

const $ = id => document.getElementById(id);
const pairedDrift=createPairedDriftPanel();
for(const method of LINEAGE_METHODS)if(![...$('lineageMethod').options].some(o=>o.value===method)){const o=document.createElement('option');o.value=method;o.textContent=procedureLabel(method);$('lineageMethod').append(o);}
const el = (tag, value) => {const node = document.createElement(tag); if (value != null) node.textContent = String(value); return node;};
const inputs = ['lineageBaseline','lineageCandidate','lineageMethod','lineagePolicy','lineageBiasMethod','lineageFold','lineageDeclaration','lineageMapping','lineageControls','lineageImportance'];
mountFilePickers({onError:text=>status(text,true)});
let example=null;
let review = null, failedInput = null, session = null, plan = null, preparation = 0, prepareTimer = null, inspecting = false;
let worker = null, workerUrl=null, receipt = null, policy = null, offset = 0, pending = null, sequence = 0, canExport = false;

function status(text, error = false) {
  $('lineageStatus').textContent = text;
  $('lineageStatus').dataset.error = String(error);
}
function inputError() {
  for (const id of ['lineageBaseline','lineageCandidate']) {
    const file = $(id).files[0];
    if (file && (!/\.(onnx|tflite|safetensors|gguf)$/i.test(file.name) || !file.size)) return 'Choose a nonempty ONNX, TFLite, SafeTensors or GGUF file.';
    if (file?.size > 512 * 1024 * 1024) return 'Browser comparisons support up to 512 MiB per file. Use the CLI for larger files.';
  }
  return null;
}
const usesImportance=()=> $('lineageMethod').value==='gguf_scalar_production'||($('lineageMethod').value==='auto'&&plan?.methods.includes('gguf_scalar_production'));
function available(busy = false) {
  $('lineageChangeScope').disabled=busy||inspecting;
  $('lineage').setAttribute('aria-busy', String(busy||inspecting));
  $('lineageRun').textContent=failedInput?'Choose another '+(failedInput==='lineageBaseline'?'reference':'deployment')+' file':plan?.preflight?.warnings.length?'Compare despite these differences':'Compare model files';
  $('lineageRun').disabled = busy || inspecting || procedureBlocked(plan,$('lineageMethod').value) || !!inputError() || !$('lineageBaseline').files.length || !$('lineageCandidate').files.length;
  $('lineageSwap').disabled=busy||inspecting||!$('lineageBaseline').files.length||!$('lineageCandidate').files.length;
  $('lineageCancel').hidden = !busy&&!inspecting;
  $('lineageProgress').hidden = !busy&&!inspecting;
  for (const id of ['lineageReceipt','lineageSearch','lineageBomFormat']) $(id).disabled = busy || !receipt;
  $('lineagePolicyDownload').disabled=busy||!policy;
  for(const id of ['lineageReviewDownload','lineageReviewPrint','lineageSuiteDownload','lineageDetail','lineageTechnicalAttachment'])$(id).disabled=busy||!review;
  $('lineageImportance').disabled=busy||!usesImportance();
  $('lineageBom').disabled = busy || !receipt || !canExport;
  $('lineageBom').textContent = busy && receipt ? 'Building BOM…' : 'Download BOM';
  for (const id of inputs) $(id).disabled = busy;
  if (!busy) {
    $('lineageImportance').disabled=!usesImportance();
    const onnx = ['lineageBaseline','lineageCandidate'].every(id => /\.onnx$/i.test($(id).files[0]?.name || ''));
    $('lineageFold').disabled = !onnx;
    if (!onnx) $('lineageFold').checked = false;
    const affine=['nearest_even','nearest_even_fp32','symmetric_int8_range'];
    const conversion = affine.includes($('lineageMethod').value)||($('lineageMethod').value==='auto'&&plan?.methods.every(m=>affine.includes(m)));
    $('lineageBiasMethod').disabled = !conversion;
    if (!conversion) $('lineageBiasMethod').value = '';
  }
}
function clear() {
  window.dispatchEvent(new Event('deepbom-lineage-invalidated'));
  pairedDrift.reset();
  failedInput=null;
  receipt = null; policy = null; review = null; session = null; canExport = false; offset = 0;
  $('lineageErrorDetails').hidden=true; $('lineageReview').replaceChildren();
  $('lineageResult').hidden = true;
  $('lineageRows').replaceChildren(); $('lineageGraph').replaceChildren();
  available(); updatePlan();
  status(inputError() || (plan?'Comparison settings changed. Review the plan, then compare the files.':'Select a reference model and a candidate. Files stay in your browser.'), !!inputError());
}
function updatePlan(){
 const method=$('lineageMethod').value,warning=[...(plan?.preflight?.warnings||[]),procedureWarning(plan,method)].filter(Boolean).join(' ');
 $('lineageProcedurePlan').textContent=plan?`${plan.deployment_format.toUpperCase()} deployment · ${plan.storage_types.join(', ')}. ${method==='auto'?plan.reason+' Planned: '+plan.methods.map(procedureLabel).join('; ')+'.':'Manual procedure: '+procedureLabel(method)+'. Other procedures will not be tested in this run.'}`:(inputError()||'Select both files to identify their storage and plan the comparisons.');
 const box=$('lineageProcedureWarning');box.hidden=!warning;box.replaceChildren(document.createTextNode(warning));
 if(warning&&plan?.preflight?.warnings.length){const swap=el('button','Swap files');swap.type='button';swap.disabled=pending!=null||inspecting;swap.onclick=()=>$('lineageSwap').click();box.append(document.createTextNode(' '),swap);}
}
function showFailure(error){
 const failure=artifactFailure(error);failedInput=!failure.retry&&['reference','deployment'].includes(error.fileRole)?(error.fileRole==='reference'?'lineageBaseline':'lineageCandidate'):null;
 status((error.fileRole?error.fileRole[0].toUpperCase()+error.fileRole.slice(1)+' file: ':'')+failure.message,true);
 $('lineageErrorDetails').hidden=false;$('lineageErrorDetails').open=false;$('lineageErrorDiagnostic').textContent=failure.diagnostic;
}
function prepareFiles({run=false}={}){
 const ticket=++preparation;clearTimeout(prepareTimer);stopWorker();
 if(pending){clearTimeout(pending.timer);pending.reject(Error('Selected files changed.'));pending=null;}
 plan=null;inspecting=false;clear();
 if(inputError()||!$('lineageBaseline').files.length||!$('lineageCandidate').files.length)return;
 inspecting=true;available();$('lineageProgress').removeAttribute('value');status('Preparation 1/4 · Loading the local analysis engine…');$('lineageProcedurePlan').textContent='Reading both files and checking their stored precision…';
 prepareTimer=setTimeout(async()=>{
  try{const next=await request({operation:'inspect',baseline:$('lineageBaseline').files[0],candidate:$('lineageCandidate').files[0]});
   if(ticket!==preparation)return;plan=next;updatePlan();status(plan.preflight?.warnings.length?'Review the file-pair warning before starting numerical comparison.':'Comparison plan ready. Review the procedures, then compare the files.');
  }catch(error){if(ticket===preparation)showFailure(error);}finally{if(ticket===preparation){inspecting=false;available();updatePlan();}}
  if(run&&ticket===preparation&&plan&&!plan.preflight?.warnings.length&&!$('lineageRun').disabled)await $('lineageRun').onclick();
 },120);
}
function stopWorker() {worker?.terminate(); worker = null; if(workerUrl)URL.revokeObjectURL(workerUrl);workerUrl=null;canExport = false;}
function startWorker() {
  stopWorker();
  const entry=globalThis.__deepbomLineageWorkerUrl||new URL('./lineage-worker.js',import.meta.url).href;
  const prelude=globalThis.__deepbomLineageWorkerUrl?`globalThis.__deepbomWorkerModuleUrl=${JSON.stringify(new URL('/web/lib/lineage-worker.js',entry).href)};`:'';
  const url=workerUrl=URL.createObjectURL(new Blob([prelude+`import ${JSON.stringify(entry)};`],{type:'text/javascript'}));
  worker = new Worker(url, {type:'module', name:'deepbom-weight-lineage'});
  worker.onmessage = ({data}) => {
    if (!pending || data.id !== pending.id) return;
    if (data.progress) {
      status(data.progress);
      if(inspecting)$('lineageProcedurePlan').textContent=data.progress;
      if (data.total > 0) { $('lineageProgress').max = data.total; $('lineageProgress').value = data.completed; }
      return;
    }
    const {resolve, reject, timer} = pending; pending = null; clearTimeout(timer);
    if (data.error) reject(Object.assign(Error(data.error),{fileRole:data.fileRole})); else resolve(data.result);
  };
  worker.onerror = event => {
    if (pending) {clearTimeout(pending.timer); pending.reject(Error(event.message || 'Comparison interrupted. Run it again.')); pending = null;}
    stopWorker();
  };
}
function request(payload) {
  if (pending) return Promise.reject(Error('A comparison or export is already running.'));
  if (!worker) startWorker();
  $('lineageProgress').removeAttribute('value');
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    pending = {id, resolve, reject, timer:setTimeout(() => {
      stopWorker(); pending = null;
      reject(Error('Comparison exceeded five minutes. Use the CLI for this file, or choose a smaller file.'));
    }, 300000)};
    worker.postMessage({id, ...payload});
  });
}
function download(blob, name) {
  downloadBlob(name, blob, window.frameElement?.ownerDocument || document);
}

function render() {
  if (!receipt) return;
  const filter = $('lineageFilter').value, query = $('lineageTensorSearch').value.trim().toLowerCase();
  const rows = receipt.tensors.filter(row => (!filter || row.status === filter) && (!query || [row.baseline,row.candidate,row.reason].some(s => s?.toLowerCase().includes(query))));
  $('lineageRows').replaceChildren(...rows.slice(offset, offset + 100).map(row => {
    const tr = el('tr');
    tr.append(el('td',row.baseline || 'No reference match'), el('td',row.candidate), el('td',row.status.replaceAll('_',' ')),
      el('td',row.compared_value_count ?? 'Not assessed'), el('td',row.maximum_error_steps == null ? '—' : row.maximum_error_steps.toPrecision(6)),
      el('td',row.numerical_similarity?.cosine == null ? 'Not assessed' : row.numerical_similarity.cosine.toPrecision(6)),
      el('td',row.numerical_similarity?.observed || 'Not assessed'),
      el('td',[row.reason || row.transformation?.kind || row.matching_basis,
        ...(row.arithmetic_diagnostics || []).filter(d => d.status === 'match').map(d => 'All values match alternative ' + d.method),
        ...(row.numerical_domain?.precast_out_of_range!=='0'&&row.numerical_domain?[`${row.numerical_domain.precast_out_of_range} pre-cast range exceedances; ${row.numerical_domain.saturation_contradictions} saturation contradictions`]:[]),
        ...(row.fp8_contract?[row.fp8_contract.scale.derivation_checked?'Block scales recomputed':'Serialized channel scales bound; observer not inferred']:[]),
        ...(row.gguf_contract?[`${row.gguf_contract.different_bytes} different encoded bytes`]:[]),
        ...(row.quantization?.contract_cautions || []).map(d => 'Schema caution: ' + d.reason)].filter(Boolean).join(' · ')));
    return tr;
  }));
  $('lineageEmpty').hidden = rows.length !== 0;
  $('lineagePage').textContent = rows.length ? `${offset + 1}–${Math.min(offset + 100, rows.length)} of ${rows.length}` : 'No matching tensor rows';
  $('lineagePrevious').disabled = offset === 0; $('lineageNext').disabled = offset + 100 >= rows.length;
}
function graph() {
  const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 720 130'); svg.setAttribute('role','img');
  svg.setAttribute('aria-label','Reference and candidate file hashes bound by this comparison');
  const add = (tag, attrs, text) => {const n = document.createElementNS(ns,tag); for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v); if (text) n.textContent = text; svg.append(n);};
  add('line',{x1:230,y1:62,x2:490,y2:62,stroke:'currentColor','stroke-dasharray':'6 5'});
  for (const [x, identity, title] of [[0,receipt.baseline,'Reference'],[490,receipt.candidate,'Candidate']]) {
    add('rect',{x:x+2,y:22,width:225,height:80,rx:10,fill:'none',stroke:'currentColor'});
    add('text',{x:x+15,y:48,'font-size':14},title); add('text',{x:x+15,y:72,'font-size':12},identity.sha256.slice(0,24)+'…');
  }
  add('text',{x:360,y:42,'text-anchor':'middle','font-size':14},'Paired-file comparison');
  $('lineageGraph').replaceChildren(svg);
}
function present() {
  const c = receipt.coverage, summary = summarizeWeightLineage(receipt);
  $('lineageResult').hidden = false;
  $('lineageChanges').innerHTML=changeSummaryMarkup(session?.context.changes,session?.context.allowed_change);
  $('lineageReview').innerHTML=review?conversionReviewMarkup(review):'';
  $('lineageProcedures').innerHTML=session?procedureResultsMarkup(session.context):'';
  $('lineageDetailLabel').hidden=!session||session.entries.length<2;
  window.dispatchEvent(new CustomEvent('deepbom-lineage-result',{detail:{receipt,policy,summary,procedures:comparisonOutcomes()}}));
  $('lineagePolicyResult').hidden=!policy;$('lineagePolicyDownload').hidden=!policy;$('lineageReceipt').hidden=!!policy;
  $('lineagePolicyResult').textContent=policy?`${policy.policy.label}: ${policy.decision} — ${policy.reasons.length?policy.reasons.map(x=>x.replaceAll('_',' ')).join('; '):'Requirements satisfied for this policy.'}`:'';
  $('lineageConclusion').textContent = procedureLabel(receipt.hypothesis.method)+' — '+summary.arithmetic;
  $('lineageCounts').textContent = `${c.matched} match · ${c.out_of_bound} out of bound · ${c.unmatched} unmatched · ${c.not_assessed} not assessed`;
  $('lineageArithmetic').textContent = receipt.hypothesis.method + (receipt.hypothesis.bias_method ? ' / bias: ' + receipt.hypothesis.bias_method : '');
  $('lineageNumeric').textContent = summary.numerical.status === 'review_required' ? 'Review numerical conditions' : summary.numerical.status === 'not_assessed' ? 'Not assessed' : 'No recorded numerical exception';
  const numericalNotes=[['int32_out_of_range','pre-cast values outside INT32'],['saturation_contradictions','saturation contradictions'],['clipped_values','values requiring clipping'],['half_step_exceedances','half-step residual exceedances'],['nonfinite_values','nonfinite values'],['schema_caution_tensors','tensors with schema cautions'],['unassessed_domain_tensors','tensors without an evaluated numerical acceptance bound']].filter(([k])=>BigInt(summary.numerical[k]||0)>0n).map(([k,label])=>`${summary.numerical[k]} ${label}.`);
  $('lineageNumericDetail').textContent=numericalNotes.join(' ')||(summary.values.assessed==='0'?'No numerical values were assessed.':'Per-tensor observations are retained in the receipt.');
  $('lineageValueCoverage').textContent = `${summary.values.assessed} / ${summary.values.candidate ?? 'unknown'} candidate values assessed`;
  $('lineageScopeDetail').textContent = `${c.unmatched_baseline.length} reference tensors unmatched; ${c.other_tensor_scopes.length} other tensor scopes. Counts exclude separately listed quantization controls.`;
  $('lineageCoverage').textContent = `${c.compared_values} values read for comparison. Receipt SHA-256: ${receipt.receipt_sha256}`;
  $('lineageNextAction').textContent = summary.next_action;
  $('lineageReferenceGaps').textContent = c.unmatched_baseline.length ? c.unmatched_baseline.join('\n') : 'No unmatched reference tensors in the reported scope.';
  $('lineageStructure').textContent = receipt.structural_comparison?.status === 'assessed' ? JSON.stringify(receipt.structural_comparison.correspondence,null,2) : 'Serialized graph comparison is unavailable for this format.';
  $('lineageDeclarationResult').textContent = receipt.declaration ? `${receipt.declaration.status} · source SHA-256 ${receipt.declaration.source.sha256}` : 'No publisher declaration supplied. This comparison tests the two selected files.';
  $('lineageControlResult').textContent = receipt.control_comparison ? JSON.stringify(receipt.control_comparison,null,2) : 'No labelled control receipts supplied.';
  $('lineageRegions').textContent = (receipt.weight_regions?.regions || []).map(r => `Rows ${r.start+1}–${r.end+1}: ${r.observed.replaceAll('_',' ')} (${r.tensor_count} tensors)`).join('\n');
  $('lineageFilter').value = ''; $('lineageTensorSearch').value = ''; offset = 0; render(); graph();
  $('lineageProcedures').querySelector('h3')?.setAttribute('tabindex','-1');
  ($('lineageChanges').querySelector('h3')||$('lineageConclusion')).focus({preventScroll:true});
  $('lineageResult').scrollIntoView({block:'start'});
}
$('lineageRun').onclick = async () => {
  if(failedInput&&!pending){$(failedInput).click();return;}
  if (pending || inputError()) return;
  if(!plan){prepareFiles();return;}
  const ticket=preparation;
  window.dispatchEvent(new Event('deepbom-lineage-invalidated'));
  pairedDrift.reset();
  receipt = null; policy = null; review = null; session = null; $('lineageErrorDetails').hidden=true; canExport = false; $('lineageResult').hidden = true; available(true); status('Preparing local comparison…');
  try {
    const result = await request({operation:'verify', baseline:$('lineageBaseline').files[0], candidate:$('lineageCandidate').files[0],
      method:$('lineageMethod').value, changeScope:$('lineageChangeScope').value, example, policyId:$('lineagePolicy').value, biasMethod:$('lineageBiasMethod').value || null, foldBatchNorm:$('lineageFold').checked,
      declarationFile:$('lineageDeclaration').files[0], mappingFile:$('lineageMapping').files[0], importanceFile:usesImportance()?$('lineageImportance').files[0]:null, controlsFile:$('lineageControls').files[0]});
    if(ticket!==preparation)return;session=result;$('lineageDetail').replaceChildren(...result.entries.map((e,i)=>{const option=el('option',procedureLabel(e.receipt.hypothesis.method));option.value=String(i);return option;}));
    const selected=preferredProcedureIndex(result.context.outcomes);
    $('lineageDetail').value=String(selected);
    ({receipt,policy,review}=result.entries[selected]);canExport = true; present(); pairedDrift.prepare(result.runtime,$('lineageBaseline').files[0],$('lineageCandidate').files[0]); status('Comparison complete. Download the receipt or a BOM with the full evidence.');
  } catch (error) {if(ticket===preparation)showFailure(error);} finally {if(ticket===preparation)available();}
};
$('lineageCancel').onclick = () => {
  if(inspecting){++preparation;clearTimeout(prepareTimer);stopWorker();if(pending){clearTimeout(pending.timer);pending.reject(Error('Preparation cancelled.'));pending=null;}inspecting=false;available();status('Preparation cancelled. Compare model files to prepare the plan again.');return;}
  stopWorker();
  if (pending) {clearTimeout(pending.timer); pending.reject(Error(receipt ? 'Export cancelled. The receipt is available; rerun the comparison to export a BOM.' : 'Comparison cancelled. You can change the files or run it again.')); pending = null;}
};
for (const id of inputs) $(id).onchange = ['lineageBaseline','lineageCandidate'].includes(id)?()=>{example=null;prepareFiles();}:clear;
$('lineageChangeScope').onchange=()=>{if(session&&!pending){session.context.allowed_change=$('lineageChangeScope').value;$('lineageChanges').innerHTML=changeSummaryMarkup(session.context.changes,session.context.allowed_change);}};
$('lineageDetail').onchange=()=>{if(!session||pending)return;({receipt,policy,review}=session.entries[Number($('lineageDetail').value)]);present();available();};
for (const [id,event] of [['lineageFilter','onchange'],['lineageTensorSearch','oninput']]) $(id)[event] = () => {offset = 0; render();};
$('lineagePrevious').onclick = () => {offset = Math.max(0, offset - 100); render();};
$('lineageNext').onclick = () => {offset += 100; render();};
$('lineageReceipt').onclick = () => {if (receipt) download(new Blob([JSON.stringify(receipt,null,2)],{type:'application/json'}),'deepbom-weight-lineage.json');};
$('lineageBom').onclick = async () => {
  if (!receipt || !canExport || pending) return;
  available(true); status('Building the BOM locally…');
  try {download(await request({operation:'export',index:Number($('lineageDetail').value||0),format:$('lineageBomFormat').value}),'deepbom-lineage.'+$('lineageBomFormat').value+'.json'); status('BOM downloaded with the complete receipt and candidate analysis.');}
  catch (error) {status(error.message,true);} finally {available();}
};
$('lineageSearch').onclick = () => {if (receipt && !pending) window.dispatchEvent(new CustomEvent('deepbom-lineage-search',{detail:{file:$('lineageCandidate').files[0],receipt}}));};
available();

$('lineagePolicyDownload').onclick=()=>{if(policy&&!pending)download(new Blob([JSON.stringify({schema:'deepbom.lineage_assessment.v1',receipt,policy},null,2)],{type:'application/json'}),'deepbom-lineage-assessment.json');};

$('lineageReviewDownload').onclick=()=>{if(review&&!pending)download(new Blob([conversionReviewDocument(review,{context:session?.context,runtime:pairedDrift.getResult()})],{type:'text/html'}),'deepbom-conversion-review.html');};

if(new URLSearchParams(location.search).get('mode')==='compare'){document.documentElement.dataset.searchMode='compare';document.title='Compare model files — DEEPBOM';}

$('lineageSuiteDownload').onclick=()=>{if(session&&!pending)download(new Blob([JSON.stringify({...session.context,selected_receipt:receipt.receipt_sha256,entries:session.entries.map(({receipt,policy})=>({receipt,policy}))},null,2)],{type:'application/json'}),'deepbom-comparison-procedures.json');};
$('lineageReviewPrint').onclick=()=>{
 if(!review||pending)return;
 const tab=window.open('','_blank');
 if(!tab){status('The print window was blocked. Download the HTML review and open it to print or save as PDF.',true);return;}
 tab.opener=null;tab.document.open();tab.document.write(conversionReviewDocument(review,{context:session?.context,runtime:pairedDrift.getResult()}));tab.document.close();
 tab.focus();setTimeout(()=>{if(!tab.closed)tab.print();},300);
};

export function compareTransferredFiles(reference,candidate,{run=true,method='auto',changeScope='any',example:exampleRecord=null}={}){
 example=exampleRecord;
 for(const [id,file]of [['lineageBaseline',reference],['lineageCandidate',candidate]]){const data=new DataTransfer();data.items.add(file);$(id).files=data.files;$(id).closest('.comparison-file-picker').querySelector('[data-file-name]').textContent=file.name;}
 $('lineageMethod').value=LINEAGE_METHODS.includes(method)?method:'auto';$('lineageChangeScope').value=['weights_only','preserve_interface_and_structure'].includes(changeScope)?changeScope:'any';prepareFiles({run});
}
$('lineageSwap').onclick=()=>{example=null;const a=$('lineageBaseline'),b=$('lineageCandidate'),first=a.files;a.files=b.files;b.files=first;for(const input of [a,b])input.closest('.comparison-file-picker').querySelector('[data-file-name]').textContent=input.files[0]?.name||'Drop a file here or choose a file';prepareFiles();};

function comparisonOutcomes() {
  return (session?.context.outcomes || []).map((outcome, i) => ({ ...outcome, tensor_reasons: lineageReasons(session.entries[i].receipt) }));
}
const browserComparison = {
  state: () => ({ phase: pending || inspecting ? 'running' : receipt ? 'complete' : plan ? 'ready' : 'empty', mode: 'comparison', message: $('lineageStatus').textContent }),
  run: () => {
    if (receipt) return { status: 'already_complete' };
    if ($('lineageRun').disabled || failedInput || !plan) throw new Error('Select both files and resolve the visible comparison requirements first.');
    $('lineageRun').click(); return { status: 'started', next: 'Poll deepbom_workspace_state.' };
  },
  read: ({ section }) => {
    if (pending || inspecting || !receipt || !session) throw new Error('Complete the current comparison before reading its evidence.');
    if (!['summary', 'comparison'].includes(section)) throw new Error('Use section=comparison here. Inspect individual files in the analyzer for findings and Model Summary rows.');
    return buildLineageChatSummary({ receipt, policy, summary: summarizeWeightLineage(receipt), procedures: comparisonOutcomes() });
  },
};
publishBrowserWorkspace(browserComparison);
mountWebMcp(async () => browserComparison);

attachReviewerDownload($('lineageTechnicalAttachment'),()=>session&&!pending?[{...session.context,entries:session.entries.map(({receipt,policy})=>({receipt,policy}))}]:[],message=>{$('lineageNextAction').textContent=message;});
