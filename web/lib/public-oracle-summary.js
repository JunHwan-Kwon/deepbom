const target=typeof document==='undefined'?null:document.getElementById('public-oracle-summary');
if(target)try{
 const response=await fetch('/evaluate/quality/public-oracles/latest.json');if(!response.ok)throw Error('Execution report unavailable');const report=await response.json();
 if(report.schema!=='deepbom.public_field_oracle_execution.v1'||!report.formats)throw Error('Unexpected report contract');
 const intro=document.createElement('p');intro.textContent=`DEEPBOM ${report.analyzer_version} · Executed ${report.generated_at}`;
 const table=document.createElement('table');table.className='fact-table';const head=document.createElement('thead'),body=document.createElement('tbody'),tr=document.createElement('tr');
 const labels=['Format','Public records','Field checks','Mismatches','Errors','Confirmed invalid inputs'];
 for(const label of labels){const th=document.createElement('th');th.textContent=label;tr.append(th);}head.append(tr);
 for(const [format,r] of Object.entries(report.formats)){const row=document.createElement('tr');for(const [i,value]of [format,r.artifacts,r.checks,r.mismatches,r.errors,r.invalid_inputs||0].entries()){const td=document.createElement('td');td.textContent=String(value);td.dataset.label=labels[i];row.append(td);}body.append(row);}
 table.dataset.mobileLabels='true';table.append(head,body);target.replaceChildren(intro,table);
}catch{target.textContent='The execution report could not be loaded. Follow the per-release artifact link; no passing result is inferred.';}
