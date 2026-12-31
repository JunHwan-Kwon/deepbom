import {mountModelAtlas,atlasLocation,writeAtlasLocation} from './model-atlas-view.js';
import {createSearchWorkerClient} from './search-worker-client.js';

export async function mountHomeAtlas({load,searchRecords,reset}) {
 const root=document.getElementById('modelAtlas'),input=document.getElementById('modelNameSearch');
 let client,view,restore,lastTerm=input.value.trim();
 const section=document.getElementById('atlasSection');let toggle=document.createElement('button');toggle.type='button';toggle.className='secondary-action';toggle.textContent='Show model map';toggle.setAttribute('aria-controls','modelAtlas');toggle.setAttribute('aria-expanded','false');section.querySelector('.atlas-section-heading').append(toggle);
 const sync=()=>{if(!toggle)return;const done=document.body.dataset.workflowState==='complete'||!document.getElementById('workflowConsole').hidden;toggle.hidden=!done;root.hidden=done&&toggle.getAttribute('aria-expanded')!=='true';};
 toggle.onclick=()=>{toggle.setAttribute('aria-expanded',String(toggle.getAttribute('aria-expanded')!=='true'));sync();};
 const observer=new MutationObserver(sync);observer.observe(document.getElementById('workflowConsole'),{attributes:true,attributeFilter:['hidden']});sync();
 const explore=document.querySelector('a[href="#atlasSection"]'),expand=()=>{toggle?.setAttribute('aria-expanded','true');sync();};explore?.addEventListener('click',expand);
 const setSelection=(id,state,options)=>{if(history.state?.deepbomComparison||location.hash==='#compare')return;if(!id&&input.value!==state.term){input.value=state.term;input.dispatchEvent(new Event('input'));}writeAtlasLocation(id,state,options);};
 const compare=(id,peer)=>import('./workspace-comparison.js').then(m=>m.openCatalogComparison(id,peer,nodes.get(id).graph?'skeleton':'tensor'));
 let nodes;
 function failure(message){
  root.hidden=false;observer.disconnect();if(toggle){toggle.onclick=null;toggle.remove();toggle=null;}explore?.removeEventListener('click',expand);
  view?.destroy();view=null;window.removeEventListener('popstate',restore);window.removeEventListener('hashchange',restore);root.replaceChildren();
  const note=document.createElement('p'),retry=document.createElement('button');note.textContent='The model map could not load. '+message;note.setAttribute('role','status');
  retry.type='button';retry.textContent='Retry model map';retry.onclick=()=>{retry.disabled=true;reset();};root.append(note,retry);
 }
 try{
  client=createSearchWorkerClient({onFailure:failure});
  const [data,catalog]=await Promise.all([client.request('init'),load()]);
  if(catalog.search_snapshot!==data.catalog.snapshot)throw Error('Catalog versions differ. Reload to update the map.');
  nodes=new Map(data.atlas.nodes.map(n=>[n.id,n]));
  view=mountModelAtlas(root,{atlas:data.atlas,request:client.request,searchRecords,onSelect:setSelection,onTravel:delta=>history.go(delta),
   modelPage:id=>catalog.entries.find(e=>e.id===id)?.href,onEvidence:id=>location.assign('/search/#evidence='+encodeURIComponent(id)),onQuery:compare,onCompare:compare});
  restore=()=>{const id=new URLSearchParams(location.hash.slice(1)).get('atlas');if(nodes.has(id))view?.restore(atlasLocation());else if(!input.value.trim()&&!location.hash)view?.restore(atlasLocation());else if(location.hash.startsWith('#catalog'))view?.restore(atlasLocation());else view?.filter(input.value);};
  window.addEventListener('popstate',restore);window.addEventListener('hashchange',restore);restore();
  return {select:id=>view?.select(id),filter(term){
   const key=term+'|'+new URL(location.href).searchParams.get('task_source');if(key===lastTerm)return;lastTerm=key;
   view?.filter(term);
  }};
 }catch(error){client?.close();failure(error.message);throw error;}
}
