import {reportImportFailure,reportExample,readableStatus,evidenceCheckSummary} from './report-import-ui.js';
import {mountFilePickers} from './file-picker.js';
if (typeof document !== "undefined") {
mountFilePickers({onError:text=>document.getElementById('status').textContent=text});
const $=id=>document.getElementById(id);let state=null,offset=0,worker=null,turn=0,exampleFile=null;const limit=25;
$('run').disabled=true;
$('request-file').addEventListener('change',()=>{turn++;worker?.terminate();exampleFile=null;$('run').disabled=!$('request-file').files.length;});
$('run').onclick=()=>run($('request-file').files[0]||exampleFile,[...$('evidence-files').files]);
$('try-example').onclick=async()=>{const id=++turn;worker?.terminate();$('run').disabled=true;try{const file=await reportExample('evidence');if(id!==turn)return;exampleFile=file;$('request-file').value='';await run(file,[]);}catch(error){if(id===turn){$('run').disabled=!exampleFile&&!$('request-file').files.length;reportImportFailure($('status'),error,'evidence review');}}};
function run(request, selected){
  const id=++turn;
  if(!request){$('status').textContent='Select a request or result JSON first.';return;}
  document.querySelector('[data-import-error]')?.remove();worker?.terminate();state=null;$('result').hidden=true;$('status').textContent='Validating records and selected bytes…';$('run').disabled=true;
  const w=worker=new Worker(new URL('./evidence-workflow-worker.js',import.meta.url),{type:'module'});
  w.onerror=e=>{if(id!==turn)return;w.terminate();$('run').disabled=false;reportImportFailure($('status'),e,'evidence review');};
  w.onmessage=({data})=>{if(id!==turn)return;w.terminate();$('run').disabled=false;if(data.error){reportImportFailure($('status'),data.error,'evidence review');return;}state=data;offset=0;$('result').hidden=false;$('status').textContent=data.acquisition==='saved_result'?data.view.validation_scope:`Checked ${data.selected_files} selected files in this browser. Missing references remain unresolved. External measurements are supplied records.`;$('verdict').textContent=readableStatus(data.view.status);$('counts').textContent=data.view.counts?`${data.view.counts.total} checks · ${data.view.counts.pass} met · ${data.view.counts.fail} not met · ${data.view.counts.not_assessed} not assessed`:`${data.view.rows.length} evidence checks`;$('identity').textContent=`Before: ${data.view.before?.sha256??'not applicable'}\nAfter: ${data.view.after?.sha256??'not applicable'}\nResult: ${data.result.result_sha256}`;$('record').textContent=JSON.stringify(data.result.document,null,2);draw();};
  w.postMessage({request,selected});
};
function draw(){if(!state)return;const term=$('search').value.toLowerCase();const rows=state.view.rows.filter(r=>JSON.stringify(r).toLowerCase().includes(term));const page=rows.slice(offset,offset+limit);$('rows').replaceChildren();$('check-summary').textContent='Select a check to inspect its source references and result.';$('detail').textContent='';for(const r of page){const b=document.createElement('button');b.type='button';b.textContent=`${r.population??r.id??r.ref?.kind??'Evidence'} · ${r.metric??''} · ${readableStatus(r.status)}`;b.onclick=()=>{$('check-summary').textContent=evidenceCheckSummary(r,state.view.source_documents);$('detail').textContent=JSON.stringify(r,null,2);};$('rows').append(b);}$('page').textContent=`${page.length?offset+1:0}–${offset+page.length} of ${rows.length} matching (${state.view.rows.length} total)`;$('prev').disabled=offset===0;$('next').disabled=offset+limit>=rows.length;}
$('search').oninput=()=>{offset=0;draw();};$('prev').onclick=()=>{offset=Math.max(0,offset-limit);draw();};$('next').onclick=()=>{offset+=limit;draw();};
function save(data,type,name){const u=URL.createObjectURL(new Blob([data],{type}));const a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),30000);}
$('save-json').onclick=()=>state&&save(JSON.stringify(state.result,null,2)+'\n','application/json','evidence-result.json');$('save-html').onclick=()=>state&&save(state.html,'text/html','evidence-report.html');
$('print').onclick=()=>{if(!state)return;const w=window.open('','_blank');if(!w){$('status').textContent='Allow the report window or download HTML and print it.';return;}w.opener=null;w.document.write(state.html);w.document.close();w.focus();w.print();};

}
