if(typeof document!=='undefined'){
const table=document.querySelector('.model-directory'),controls=document.getElementById('modelDirectoryControls'),status=document.getElementById('modelDirectoryStatus');
if(table&&controls){
 const rows=[...table.tBodies[0].rows],search=document.createElement('input'),format=document.createElement('select'),order=document.createElement('select');
 search.type='search';search.placeholder='Model name, file or SHA-256 prefix';search.setAttribute('aria-label','Filter model and file names');format.setAttribute('aria-label','Filter model format');order.setAttribute('aria-label','Sort model files');
 format.add(new Option('All formats',''));for(const value of [...new Set(rows.map(r=>r.dataset.format))].sort())format.add(new Option(value.toUpperCase(),value));
 order.add(new Option('Name A–Z','asc'));order.add(new Option('Name Z–A','desc'));
 const params=new URLSearchParams(location.search);search.value=params.get('q')||'';format.value=params.get('format')||'';
 function render(){const terms=search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);let count=0;for(const row of rows){row.hidden=!!(format.value&&row.dataset.format!==format.value)||!terms.every(t=>(row.textContent+' '+(row.dataset.sha256||'')).toLowerCase().includes(t));if(!row.hidden)count++;}for(const row of [...rows].sort((a,b)=>a.cells[0].textContent.localeCompare(b.cells[0].textContent)*(order.value==='desc'?-1:1)))table.tBodies[0].append(row);status.textContent=`${count} ${count===1?'file':'files'} shown of ${rows.length}`;const url=new URL(location.href);for(const [key,value]of [['q',search.value],['format',format.value]])if(value)url.searchParams.set(key,value);else url.searchParams.delete(key);history.replaceState(null,'',url);}
 controls.append(search,format,order);controls.hidden=false;search.oninput=format.onchange=order.onchange=render;render();
}
}
