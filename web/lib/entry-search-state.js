// Query state is shareable; scroll position belongs only to this history entry.
export function entrySearchState(input,{render,setDeclared,getDeclared}){
 const save=()=>history.replaceState({...history.state,entrySearch:{q:input.value,y:scrollY}},'');
 const write=()=>{
  const url=new URL(location.href),q=input.value.trim();
  if(q!==(url.searchParams.get('q')||'')&&new URLSearchParams(url.hash.slice(1)).has('atlas'))url.hash='';
  if(q)url.searchParams.set('q',q);else url.searchParams.delete('q');
  if(getDeclared())url.searchParams.set('task_source','declared');else url.searchParams.delete('task_source');
  if(url.href!==location.href)history.replaceState({...history.state,entrySearch:null},'',url);
 };
 const restore=async({preserveMatching=false}={})=>{
  const url=new URL(location.href),next=(url.searchParams.get('q')||'').slice(0,input.maxLength),declared=url.searchParams.get('task_source')==='declared';
  // Hash-only workspace travel must retain the original result nodes and focus anchor.
  if(preserveMatching&&input.value.trim()===next&&getDeclared()===declared)return;
  input.value=next;setDeclared(declared);
  const saved=history.state?.entrySearch,q=input.value;
  await render();
  if(saved?.q===q&&input.value===q&&Number.isFinite(saved.y))requestAnimationFrame(()=>scrollTo(0,saved.y));
 };
 document.addEventListener('click',e=>{if(e.target.closest?.('a[href]'))save();},{capture:true});
 window.addEventListener('pagehide',save);
 window.addEventListener('popstate',()=>restore({preserveMatching:true}));
 window.addEventListener('pageshow',e=>{if(e.persisted)restore();});
 return {write,restore};
}
