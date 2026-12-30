import {reviewerDeliverables} from './reviewer-deliverables.js';
import {openLocalWeightComparison} from './workspace-comparison.js';
import {sha256FileHex} from './hash.js';
import {downloadReceiptShare} from './library-share.js';
import {reviewerMarkup,reviewerHtml,reviewCsv,reviewTables,reviewXlsx,reviewDocx,reviewBundle} from './reviewer-exports.js';
import {downloadBlob,downloadText} from './download.js';
if(typeof document!=='undefined'){
const $=id=>document.getElementById(id);
let record=null,chain=null,documents=[],selection=[],requestId=0,worker,exampleController;
const status=message=>$('review-status').textContent=message;
const filename=(source,suffix)=>'deepbom-'+source.record_sha256.slice(0,12)+'.'+suffix;
function clear(){exampleController?.abort();exampleController=null;$('lineage-export').disabled=false;record=null;chain=null;documents=[];$('review-output').replaceChildren();$('chain-output').replaceChildren();$('review-actions').hidden=true;worker?.terminate();worker=null;requestId++;$('build-review').disabled=!selection.length;}
function selected(){
 clear();$('file-order').replaceChildren();
 selection.forEach((file,i)=>{const li=document.createElement('li'),label=document.createElement('span');label.textContent=file.name;li.append(label);
  for(const [delta,title] of [[-1,'Move earlier'],[1,'Move later']]){const b=document.createElement('button');b.type='button';b.textContent=title;b.disabled=i+delta<0||i+delta>=selection.length;b.addEventListener('click',()=>{[selection[i],selection[i+delta]]=[selection[i+delta],selection[i]];selected();});li.append(b);}$('file-order').append(li);
 });status(selection.length?`${selection.length} evidence file(s) selected. Receipt continuity uses this order.`:'Choose evidence JSON to begin.');$('build-review').disabled=!selection.length;
}
$('evidence-input').addEventListener('change',e=>{selection=Array.from(e.target.files);selected();});
$('model-input').addEventListener('change',()=>{clear();status('Original files changed. Build the record again to check full hashes.');});
$('declarations-input').addEventListener('change',()=>{clear();status('Annotations changed. Build the record again.');});
for(const name of ['dragover','drop'])$('review-drop').addEventListener(name,e=>{e.preventDefault();if(name==='drop'){selection=Array.from(e.dataTransfer.files);selected();}});
$('build-review').addEventListener('click',async()=>{
 if(selection.length>64||selection.some(f=>!f.size||f.size>16*1024*1024)||selection.reduce((n,f)=>n+f.size,0)>64*1024*1024){status('Use 1–64 nonempty JSON files, at most 16 MiB each and 64 MiB combined.');return;}
 clear();const id=requestId,selectedFiles=[...selection],declaration=$('declarations-input').files[0],artifacts=Array.from($('model-input').files);const button=$('build-review');button.disabled=true;status('Checking source digests and preparing the technical record…');
 try{
  const files=[];for(const f of selectedFiles){files.push({name:f.name,text:await f.text()});if(id!==requestId)return;}
  if(declaration?.size>65536)throw Error('Annotations exceed 64 KiB.');
  const declarationText=declaration?await declaration.text():null;if(id!==requestId)return;
  worker=new Worker(new URL('./reviewer-worker.js',import.meta.url),{type:'module'});
  worker.onerror=()=>{if(id!==requestId)return;$('lineage-export').disabled=false;status('The local review worker could not finish. Your source files are unchanged.');button.disabled=false;};
  worker.onmessage=({data})=>{if(data.id!==requestId)return;if(data.kind==='lineage-bom'){$('lineage-export').disabled=false;if(data.error){status(data.error);return;}downloadText('deepbom-lineage-'+data.format+'.json',JSON.stringify(data.bom,null,2),'application/json');status('Declared lineage exported; original receipts are unchanged.');return;}if(data.progress){status(data.progress);return;}button.disabled=false;
   if(data.error){status(data.error);return;}
   ({record,chain,documents}=data);render();$('review-actions').hidden=false;status('Source contracts checked; content digests recorded. Publisher identity is not authenticated. Original-file checks, if requested, appear separately.');$('review-output').focus();
  };worker.postMessage({id,files,declaration:declarationText,artifacts});
 }catch(e){if(id!==requestId)return;status(e.message);button.disabled=false;}
});
function render(){
 const selectedTable=$('csv-table').value,tables=reviewTables(record);
 $('csv-table').replaceChildren(...Object.keys(tables).map(name=>{const option=document.createElement('option');option.value=name;option.textContent=name.replaceAll('_',' ');return option;}));
 $('csv-table').value=Object.hasOwn(tables,selectedTable)?selectedTable:'inventory';
 $('review-output').innerHTML=reviewerMarkup(record,{family:$('standard-filter').value,limit:40});
 $('chain-output').replaceChildren();if(!chain){$('download-chain').hidden=true;if(record.changes.length){const note=document.createElement('p');note.textContent='No single timeline is shown. Select up to 128 distinct receipt steps in order. Alternative reports for one pair need a common explicit receipt chain. Overlapping chains must agree on adjacent steps.';$('chain-output').append(note);}return;}$('download-chain').hidden=false;
 const p=document.createElement('p');p.textContent=chain.boundary;$('chain-output').append(p);
 const ol=document.createElement('ol');ol.className='receipt-timeline';
 chain.steps.forEach((s,i)=>{const li=document.createElement('li');li.className=s.continuity==='artifact_mismatch'?'chain-break':'';const h=document.createElement('h3');h.textContent=`Step ${i+1}: ${s.receipt.baseline.filename||s.receipt.baseline.sha256.slice(0,12)} → ${s.receipt.candidate.filename||s.receipt.candidate.sha256.slice(0,12)}`;const line=document.createElement('p');line.textContent=`${s.continuity.replaceAll('_',' ')} · ${s.receipt.hypothesis.method} · ${s.receipt.status}`;const details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');summary.textContent='Full identities and receipt';pre.textContent=JSON.stringify({previous_receipt_sha256:s.previous_receipt_sha256,baseline:s.receipt.baseline,candidate:s.receipt.candidate,receipt_sha256:s.receipt.receipt_sha256,coverage:s.receipt.coverage},null,2);details.append(summary,pre);li.append(h,line,details);ol.append(li);});$('chain-output').append(ol);
}
const lineageExport=document.createElement('details');lineageExport.innerHTML='<summary>Export declared lineage as CycloneDX or SPDX</summary><p>Continuity alone does not establish ancestry. Supply a JSON array with one entry per step: {"relationship":"descendant" or "variant", "source":"your build record", "notes":"reason for change"}. Your declaration is kept separate from each original receipt.</p><label>Relationship declarations<textarea id="lineage-relations" rows="6" maxlength="262144"></textarea></label><label>Standard<select id="lineage-format"><option value="cyclonedx">CycloneDX 1.7</option><option value="spdx">SPDX 2.3</option><option value="spdx-3.0.1">SPDX 3.0.1</option></select></label><button type="button" id="lineage-export">Download declared lineage BOM</button>';
const continuation=document.createElement('details');continuation.id='artifactInputDisclosure';continuation.innerHTML='<summary>Continue with the next model version</summary><p>The previous receipt identifies its candidate but does not contain its weights. Select that exact candidate as the next reference, plus the new model file. Both stay local.</p><label>Previous candidate model file<input type="file" id="continue-reference"></label><label>Next model file<input type="file" id="continue-candidate"></label><button id="continue-chain" type="button">Check reference identity and compare</button>';$('chain').append(continuation);$('continue-chain').onclick=async()=>{const b=$('continue-chain'),id=requestId;try{if(!chain)throw Error('Build the previous receipt chain first.');const referenceFile=$('continue-reference').files[0],file=$('continue-candidate').files[0];if(!referenceFile||!file)throw Error('Choose both model files.');if(referenceFile.size+file.size>512*1024*1024)throw Error('Use the CLI for a pair above 512 MiB.');b.disabled=true;status('Checking that the next reference is the previous candidate…');const previousChain=chain,expected=chain.steps.at(-1).receipt.candidate.sha256;const actual=await sha256FileHex(referenceFile);if(id!==requestId)return;if(referenceFile!==$('continue-reference').files[0]||file!==$('continue-candidate').files[0])throw Error('Model selection changed. Check the currently selected pair again.');if(chain!==previousChain)throw Error('The receipt selection changed. Review the current chain and try again.');if(actual!==expected)throw Error('The reference hash differs from the previous candidate. The chain would be broken.');openLocalWeightComparison(file,{referenceFile});status('Reference identity matches. Download the next receipt after comparison and append it here.');}catch(e){if(id===requestId)status(e.message);}finally{b.disabled=false;}};
$('chain').append(lineageExport);const share=document.createElement('button');share.textContent='Download a local summary card';share.onclick=()=>{if(chain)downloadReceiptShare(chain);else status('Build a receipt chain first.');};$('chain').append(share);
$('lineage-export').addEventListener('click',()=>{try{if(!chain)throw Error('Build a linked receipt chain first.');if($('lineage-relations').value.length>262144)throw Error('Relationship declarations exceed 256 KiB.');const relations=JSON.parse($('lineage-relations').value);$('lineage-export').disabled=true;status('Building the declared lineage BOM in the local worker…');worker.postMessage({id:requestId,kind:'lineage-bom',format:$('lineage-format').value,relations});}catch(e){$('lineage-export').disabled=false;status(e.message);}});
$('standard-filter').addEventListener('change',()=>{if(record)render();});
for(const format of ['json','html','csv','xlsx','docx','bundle','chain'])$('download-'+format).addEventListener('click',async e=>{
 if(!record)return;
 const id=requestId,source=record,sourceChain=chain,sourceDocuments=documents,table=$('csv-table').value;
 const b=e.currentTarget,old=b.textContent;b.disabled=true;b.textContent='Preparing…';
 await new Promise(r=>setTimeout(r,0));
 try{
  if(id!==requestId)return;
  const result=format==='json'?JSON.stringify(source,null,2):format==='html'?reviewerHtml(source):format==='csv'?reviewCsv(reviewTables(source)[table]):format==='chain'?JSON.stringify(sourceChain,null,2):format==='xlsx'?reviewXlsx(source):format==='docx'?reviewDocx(source):await reviewBundle(source,sourceDocuments);
  // A later selection invalidates the pending download, including its filename.
  if(id!==requestId)return;
  const suffix=format==='bundle'?'zip':format==='chain'?'chain.json':format==='csv'?table+'.csv':format;
  if(result instanceof Blob)downloadBlob(filename(source,suffix),result);else downloadText(filename(source,suffix),result,format==='html'?'text/html':'text/plain');
  status('Download prepared. Sources and limitations remain in the record.');
 }catch(error){if(id===requestId)status(error.message);}finally{b.disabled=false;b.textContent=old;}
});
$('download-attachment').addEventListener('click',()=>{if(!record)return;const name=$('attachment-kind').value;const value=reviewerDeliverables(record)[name];if(value)downloadText(name,JSON.stringify(value,null,2),'application/json');});
$('print-review').addEventListener('click',()=>window.print());
$('try-review').addEventListener('click',async()=>{
 clear();const id=requestId,controller=new AbortController();exampleController=controller;
 status('Loading an authored fine-tuning example…');
 try{
  const response=await fetch('/guides/compare-model-artifacts/examples/fine-tuned/evidence.json',{signal:controller.signal});
  if(!response.ok)throw Error('Example could not load.');const content=await response.text();
  if(id!==requestId)return;
  exampleController=null;selection=[new File([content],'fine-tuned-comparison.json',{type:'application/json'})];selected();$('build-review').click();
 }catch(e){if(id===requestId&&e.name!=='AbortError')status(e.message);}
 finally{if(exampleController===controller)exampleController=null;}
});

window.addEventListener('beforeprint',()=>{if(record)$('review-output').innerHTML=reviewerMarkup(record,{family:$('standard-filter').value});});
window.addEventListener('afterprint',()=>{if(record)render();});

}
