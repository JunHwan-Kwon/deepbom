import {mountModelAtlas,atlasLocation,writeAtlasLocation} from './model-atlas-view.js';
import {createSearchWorkerClient} from './search-worker-client.js';

export async function mountHomeAtlas({load,searchRecords,reset}) {
 const root=document.getElementById('modelAtlas'),input=document.getElementById('modelNameSearch');
 let client,view,restore,lastTerm=input.value.trim();
 const setSelection=(id,state,options)=>{if(!id&&input.value!==state.term){input.value=state.term;input.dispatchEvent(new Event('input'));}writeAtlasLocation(id,state,options);};
 const compare=(id,peer)=>{if(!peer&&!window.dispatchEvent(new CustomEvent('deepbom:compare-public',{cancelable:true,detail:{id}})))return;const params=new URLSearchParams({model:id,metric:nodes.get(id).graph?'skeleton':'tensor'});if(peer)params.set('compare',peer);location.assign('/search/#'+params);};
 let nodes;
 function failure(message){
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
