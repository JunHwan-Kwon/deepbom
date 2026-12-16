import {matchesModelQuery,suggestModelQueries} from './model-query.js';
let mounted = false;
export function mountEntryDiscovery() {
if (mounted || typeof document === "undefined") return;
const input=document.getElementById('modelNameSearch'),form=document.getElementById('modelSearchForm'),root=document.getElementById('homeSearchResults'),status=document.getElementById('homeSearchStatus');
if (!input || !form || !root || !status) return;
mounted = true;
let entries=[],loaded=false,loading=null;
const node=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
const link=(label,url)=>{const a=node('a',label);a.href=url;return a;};
async function load(){
 if(loaded)return;loading??=fetch('/web/data/discovery.json',{credentials:'omit',referrerPolicy:'no-referrer'}).then(async response=>{if(!response.ok)throw Error('Public catalog unavailable.');const data=await response.json();if(data.schema!=='deepbom.entry_discovery.v1')throw Error('Unsupported catalog.');entries=data.entries;loaded=true;}).catch(error=>{loading=null;throw error;});return loading;
}
async function render(){
 const value=input.value.trim(),term=value.toLocaleLowerCase();root.hidden=!term;status.textContent='';
 if(!term){root.replaceChildren();return;}
 status.textContent=loaded?'':'Loading public model names…';
 try{await load();if(value!==input.value.trim())return;
  const rows=entries.filter(m=>matchesModelQuery(`${m.title} ${m.description} ${m.keywords||''}`,term));
  rows.sort((a,b)=>Number(b.title.toLocaleLowerCase()===term)-Number(a.title.toLocaleLowerCase()===term)||Number(a.kind==='guide')-Number(b.kind==='guide')||a.title.localeCompare(b.title));
  const heading=node('h3',`${rows.length} results`);root.replaceChildren(heading);
  for(const row of rows.slice(0,12)){
   const item=node('article'),title=node('h4',row.title),details=node('p',row.kind==='guide'?row.description:`${row.format} · revision ${row.revision.slice(0,12)} · ${row.description}`),actions=node('nav');actions.setAttribute('aria-label',`${row.title} actions`);
   if(row.structure)actions.append(link('Compare structure',row.structure));
   if(row.bom){
    const bom=link('Download BOM',row.bom);let downloading=false;
    bom.onclick=async event=>{
     if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
     event.preventDefault();if(downloading)return;downloading=true;bom.textContent='Preparing BOM…';
     try{
      const response=await fetch(row.bom,{credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(30000)});
      if(!response.ok)throw Error('Download failed');const blob=await response.blob(),url=URL.createObjectURL(blob),a=link('Download',url);
      a.download=row.title.replace(/[^a-zA-Z0-9._-]/g,'-')+'.cyclonedx.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
     }catch{status.textContent='Could not download this BOM. Try again or open its inspection evidence.';}
     finally{downloading=false;bom.textContent='Download BOM';}
    };actions.append(bom);
   }
   if(row.evidence)actions.append(link('Inspection evidence',row.evidence));
   if(row.href)actions.append(link('Read guide',row.href));
   item.append(title,details,actions);root.append(item);
  }
  if(!rows.length){
   const suggestions=suggestModelQueries(entries,value);
   if(suggestions.length){const nearby=node('div');nearby.className='entry-suggestions';nearby.append(node('p','Nearby catalog names — versions or sizes may differ:'));
    for(const title of suggestions){const choice=node('button',title);choice.type='button';choice.onclick=()=>{input.value=title;input.focus();render();};nearby.append(choice);}root.append(nearby);
   }
  }
  status.textContent=rows.length>12?'Showing the first 12 results. Refine the name to narrow the list.':rows.length?`${rows.length} results. Search stays in this browser. BOM links refer to the displayed revision.`:'No matching public record. Try a broader name or select your local model file.';
 }catch{if(value!==input.value.trim())return;status.textContent='Could not load the public catalog. Try again, or open Search from the navigation.';}
}
input?.addEventListener('input',render);form?.addEventListener('submit',event=>{event.preventDefault();render();});
render();

}
