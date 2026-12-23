import {modelOrbit} from './model-atlas-orbit.js';
import {modelPagePath} from './model-presentation.js';
const el=(tag,copy,cls)=>{const n=document.createElement(tag);if(copy!=null)n.textContent=copy;if(cls)n.className=cls;return n;};
const button=(label,action,cls)=>{const b=el('button',label,cls);b.type='button';b.onclick=action;return b;};
const short=value=>value.split('/').at(-1),pct=value=>Number.isFinite(value)?value.toFixed(1)+'%':'Not assessed';
const PAGE=8,MODELS=12;
const quantity=(count,unit)=>count+' '+(count===1?unit.replace(/s$/,''):unit);
const empty=()=>({id:null,view:'models',part:null,storage:null,page:0,group:'',term:''});
export function atlasHash(s){
 const p=new URLSearchParams();if(s.id)p.set('atlas',s.id);else p.set('catalog','');
 for(const k of ['view','part','storage','page','group','term'])if(s[k]&&!(k==='view'&&s[k]==='models'))p.set(k,String(s[k]));
 return '#'+p.toString().replace(/^catalog=/,'catalog');
}
export function atlasLocation(hash=location.hash){
 const p=new URLSearchParams(hash.slice(1)),saved=history.state?.deepbomAtlas;
 const s={...empty(),id:p.get('atlas'),view:p.get('view')||'models',part:p.get('part'),storage:p.get('storage'),page:Number(p.get('page')||0),group:p.get('group')||'',term:p.get('term')||(!p.get('atlas')?new URL(location.href).searchParams.get('q')||'':'')};
 return saved?.hash===hash?{...s,key:saved.key,pose:saved.pose}:s;
}
export function writeAtlasLocation(id,state,{replace=false}={}){
 const url=new URL(location.href);url.hash=atlasHash(state);if(!id){if(state.term)url.searchParams.set('q',state.term);else url.searchParams.delete('q');}const value={...history.state,deepbomAtlas:{key:state.key,pose:state.pose,hash:url.hash}};
 history[replace?'replaceState':'pushState'](value,'',url);
}

/** A single scene, with an evidence inspector and a reversible exploration trail. */
export function mountModelAtlas(root,{atlas,request,onQuery,onCompare,onSelect=()=>{},onTravel=null,onEvidence=null,inspectionSummary=null,searchRecords=null,onSearch=()=>{}}){
 const nodes=new Map(atlas.nodes.map(n=>[n.id,n])),compact=matchMedia('(max-width:600px)'),cache=new Map(),peerCache=new Map(),trail=[];
 let current=empty(),cursor=-1,detail=null,shared=[],serial=0,disposed=false,sequence=0,error=null;
 root.replaceChildren();root.className='model-atlas';
 const top=el('div',null,'atlas-toolbar'),searchLabel=el('label','Find in the sphere'),search=el('input');search.type='search';search.placeholder='Model name or architecture';search.setAttribute('aria-label','Find a model in the atlas');searchLabel.append(search);
 const modes=el('div',null,'atlas-modes');modes.setAttribute('role','group');modes.setAttribute('aria-label','Evidence lens');
 const lenses=new Map();for(const [id,label]of [['models','Models'],['inside','Inside model'],['lineage','Lineage']]){const b=button(label,()=>visit({...current,view:id,part:null,storage:null,page:0}));lenses.set(id,b);modes.append(b);}top.append(searchLabel,modes);root.append(top);
 const groups=el('div',null,'atlas-filters'),groupSelect=el('select'),filters=new Map();groupSelect.className='atlas-group-select';groupSelect.setAttribute('aria-label','Filter atlas model group');
 for(const g of [{id:'',label:'All',count:atlas.nodes.length},...atlas.groups]){groupSelect.add(new Option(`${g.label} · ${g.count}`,g.id));const b=button(`${g.label} ${g.count}`,()=>visit({...empty(),term:current.term,group:g.id}));b.dataset.color=g.color||'slate';filters.set(g.id,b);groups.append(b);}groupSelect.onchange=()=>visit({...empty(),term:current.term,group:groupSelect.value});root.append(groups,groupSelect);
 const journey=el('nav',null,'atlas-journey');journey.setAttribute('aria-label','Exploration history');
 const back=button('← Back',()=>travel(-1)),forward=button('Forward →',()=>travel(1)),crumbs=el('div',null,'atlas-breadcrumbs');back.dataset.atlasBack='';forward.dataset.atlasForward='';journey.append(back,forward,crumbs);root.append(journey);
 const content=el('div',null,'atlas-content'),chart=el('div',null,'atlas-chart'),panel=el('section',null,'atlas-panel');panel.setAttribute('aria-label','Selected model and its evidence');
 const globe=document.createElementNS('http://www.w3.org/2000/svg','svg');globe.classList.add('atlas-svg','atlas-orbit');globe.setAttribute('role','group');globe.setAttribute('aria-label','Model evidence sphere. Drag to rotate. Arrow keys move between nodes; Enter explores; Escape goes back.');
 const motion=button('Pause rotation',()=>orbit.toggle());motion.dataset.atlasMotion='';
 const orbit=modelOrbit(globe,{activate:n=>n.kind==='model'?select(n.id):visit({...current,view:n.kind==='storage'?'storage':'inside',part:n.kind==='component'?n.id:null,storage:n.kind==='storage'?n.id:null}),onMotion:running=>{motion.textContent=running?'Pause rotation':'Resume rotation';motion.setAttribute('aria-pressed',String(running));motion.disabled=matchMedia('(prefers-reduced-motion:reduce)').matches;}});
 const key=el('div',null,'atlas-orbit-key'),controls=el('div',null,'atlas-orbit-controls');controls.append(motion,button('↶ Rotate',()=>orbit.rotate(-.5)),button('Rotate ↷',()=>orbit.rotate(.5)),button('Reset view',()=>orbit.reset()),button('All models',()=>visit(empty())));
 const peek=button('View selected evidence ↓',()=>panel.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'}),'atlas-mobile-evidence');
 const caption=el('p',null,'atlas-caption');chart.append(globe,key,controls,peek,caption);content.append(chart,panel);root.append(content);
 const live=el('p',null,'atlas-status');live.setAttribute('role','status');live.setAttribute('aria-live','polite');root.append(live);
 const legend=el('details',null,'atlas-legend');legend.append(el('summary','How to read this sphere'));
 for(const [kind,label]of [['declared','Dashed: publisher-declared parent → child'],['arithmetic','Solid: recorded weight comparison'],['structure','Dotted: structural similarity; stronger color means greater overlap'],['shared','Short dashes: selected-pattern coverage across models'],['containment','Fine links: evidence within the selected model']]){const n=el('p',label);n.dataset.kind=kind;legend.append(n);}legend.append(el('p','Positions support navigation. They are not learned weight embeddings, evolutionary distances or proof of ancestry.'));root.append(legend);
 const color=id=>atlas.groups.find(g=>g.id===nodes.get(id)?.group)?.color||'slate';
 const declarations=()=>atlas.declarations.filter(d=>d.child===current.id||d.parents.includes(current.id));
 const matching=()=>{const ids=current.term&&searchRecords?new Set(searchRecords(current.term).map(n=>n.id)):null;return atlas.nodes.filter(n=>(!current.group||n.group===current.group)&&(!current.term||(ids?ids.has(n.id):current.term.toLowerCase().split(/\s+/).every(w=>(n.label+' '+n.architecture.join(' ')).toLowerCase().includes(w)))));};
 const part=()=>detail?.components.groups.find(g=>g.id===current.part);
 const normalize=s=>({...empty(),...s,id:nodes.has(s.id)?s.id:null,view:['models','inside','lineage','storage'].includes(s.view)?s.view:'models',page:Math.max(0,Math.floor(Number(s.page)||0)),group:atlas.groups.some(g=>g.id===s.group)?s.group:'',term:String(s.term||'').slice(0,4096)});
 function checkpoint(){if(cursor<0)return;current.pose=orbit.pose();trail[cursor]={...current};onSelect(current.id,current,{replace:true});}
 async function visit(next){const s=normalize(next);if(atlasHash(s)===atlasHash(current))return;const orient=s.id&&s.id!==current.id;checkpoint();s.key='atlas-'+Date.now().toString(36)+'-'+ ++sequence;s.pose=null;trail.splice(cursor+1);trail.push(s);cursor=trail.length-1;onSelect(s.id,s);return apply(s,orient);}
 async function restore(s){s=normalize(s);if(current.key&&s.key===current.key&&atlasHash(current)===atlasHash(s))return;
  const index=trail.findIndex(n=>n.key&&n.key===s.key);if(index>=0){cursor=index;s={...s,pose:trail[index].pose||s.pose};}else{if(!s.key)s.key='atlas-'+Date.now().toString(36)+'-'+ ++sequence;trail.splice(cursor+1);trail.push(s);cursor=trail.length-1;onSelect(s.id,s,{replace:true});}return apply(s);
 }
 function travel(delta){if(cursor+delta<0||cursor+delta>=trail.length)return;checkpoint();if(onTravel){onTravel(delta);return;}cursor+=delta;onSelect(trail[cursor].id,trail[cursor],{replace:true});void apply(trail[cursor]);}
 function select(id,{navigate=true}={}){if(!nodes.has(id))return Promise.resolve();const s={...empty(),id};return navigate?visit(s):restore(s);}
 async function apply(s,orient=false){
  const token=++serial,previous=current.id;current={...s};shared=[];error=null;search.value=current.term;groupSelect.value=current.group;
  if(current.id!==previous)detail=null;root.toggleAttribute('data-loading',Boolean(current.id&&!detail));root.setAttribute('aria-busy',String(Boolean(current.id)));
  if(current.id)root.dataset.selectedModel=current.id;else{delete root.dataset.selectedModel;detail=null;}
  render();if(!current.id){root.setAttribute('aria-busy','false');if(current.pose)orbit.restore(current.pose);return;}
  try{
   if(!cache.has(current.id)){const id=current.id;cache.set(id,request('atlas-model',{id}).catch(e=>{cache.delete(id);throw e;}));}
   const result=await cache.get(current.id);if(disposed||token!==serial)return;detail=result;
   if(current.part&&!part()){current.part=null;live.textContent='That structure is not in this snapshot. Showing the model.';}
   if(current.part){const id=current.id,component=current.part,key=id+'|'+component;if(!peerCache.has(key))peerCache.set(key,request('atlas-component',{id,component}).catch(e=>{peerCache.delete(key);throw e;}));render();const peers=await peerCache.get(key);if(disposed||token!==serial)return;shared=peers.peers;}
   if(current.view==='storage'&&!detail.globe_summary?.dtypes.some(([type])=>'storage:'+type===current.storage))current.storage=null;
   render();if(current.pose)orbit.restore(current.pose);else if(current.part||current.storage)await orbit.focus(current.part||current.storage);else if(orient){const first=globe.querySelector('[data-layer=architecture]');if(first)await orbit.focus(first.dataset.orbitId);else await orbit.rotate(0);}
   if(disposed||token!==serial)return;live.textContent=current.part?`${shared.length} models share ${part().label}.`:current.view==='storage'?'Stored tensor inventory selected.':`${nodes.get(current.id).label}. ${detail.neighbors.length} structural neighbors; ${detail.components.groups.length} internal groups.`;
  }catch(e){if(!disposed&&token===serial){error=e;render();live.textContent='Evidence could not load. Retry or choose another model.';}}
  finally{if(!disposed&&token===serial){root.removeAttribute('data-loading');root.setAttribute('aria-busy','false');}}
 }
 function render(){
  for(const [id,b]of lenses){b.disabled=id!=='models'&&!current.id;b.setAttribute('aria-pressed',String(current.view===id));}for(const [id,b]of filters)b.setAttribute('aria-pressed',String(current.group===id));
  back.disabled=cursor<=0;forward.disabled=cursor+1>=trail.length;crumbs.replaceChildren(button('Catalog',()=>visit(empty())));
  if(current.id){crumbs.append(el('span','/'),button(short(nodes.get(current.id).label),()=>visit({...empty(),id:current.id})));if(current.view!=='models')crumbs.append(el('span','/'),button(current.view==='lineage'?'Declared lineage':current.view==='storage'?'Tensor storage':'Internal structure',()=>visit({...current,part:null,storage:null})));if(part())crumbs.append(el('span','/'),el('strong',part().examples?.[0]?.op||part().label));}
  draw();renderPanel();peek.hidden=!current.id;peek.textContent=current.id?'Evidence · '+short(nodes.get(current.id).label)+' ↓':'View evidence ↓';
 }
 function draw(){
  let rows=[],links=[];const parts=detail?.components,chosen=part();
  if(!current.id){const all=matching();current.page=Math.min(current.page,Math.max(0,Math.ceil(all.length/MODELS)-1));rows=all.slice(current.page*MODELS,(current.page+1)*MODELS).map(n=>({id:n.id,kind:'model',label:short(n.label),color:color(n.id)}));}
  else{
   const peers=current.part?shared.slice(0,6).map(p=>({...p,score:p.coverage})):detail?.neighbors||[];
   const ids=new Set([current.id]);
   for(const d of declarations())for(const parent of d.parents){ids.add(d.child);ids.add(parent);links.push({from:parent,to:d.child,kind:'declared'});}
   if(current.view!=='lineage')for(const p of peers){ids.add(p.id);links.push({from:current.part||current.id,to:p.id,kind:current.part?'shared':'structure',score:p.score});}
   if(current.view!=='lineage')for(const r of atlas.comparisons)if(r.from===current.id||r.to===current.id){ids.add(r.from);ids.add(r.to);links.push({...r,kind:'arithmetic'});}
   rows=[...ids].slice(0,11).map(id=>({id,kind:'model',label:(id===current.id?'Selected · ':peers.find(p=>p.id===id)?pct(peers.find(p=>p.id===id).score)+' · ':'')+short(nodes.get(id).label),color:color(id),selected:id===current.id}));
   if(parts){
    const seen=new Set(),unique=parts.groups.filter(g=>{const key=(g.examples?.[0]?.op||g.label)+'|'+g.descriptor;if(seen.has(key))return false;seen.add(key);return true;});
    let shown;
    if(current.view==='inside'){current.page=Math.min(current.page,Math.max(0,Math.ceil(parts.groups.length/PAGE)-1));shown=parts.groups.slice(current.page*PAGE,(current.page+1)*PAGE);}
    else{seen.clear();shown=parts.kind==='graph'?unique.slice(0,6):unique.filter(g=>{const key=g.label.split('.')[0];if(seen.has(key))return false;seen.add(key);return true;}).slice(0,6);for(const g of unique)if(shown.length<6&&!shown.includes(g))shown.push(g);}
    if(chosen&&!shown.includes(chosen))shown=[chosen,...shown.slice(0,PAGE-1)];
    const max=Math.max(1,...shown.map(g=>g.count));
    for(const g of shown){rows.push({id:g.id,kind:'component',slot:parts.groups.indexOf(g),label:g.label+' · '+quantity(g.count,g.unit),shortLabel:g.examples?.[0]?.op?g.examples[0].op.replace('DepthwiseConv','Depthwise')+' '+g.descriptor.split(' · ').slice(0,2).join(' ').replace('kernel ','').replace('stride ','s').replaceAll(' × ','×')+' · ×'+g.count:g.count+'× '+g.label.split('.').slice(-2).join('.'),color:parts.kind==='graph'?({convolution:'blue',matrix:'violet',reduction:'amber',elementwise:'teal'}[g.family]||'slate'):color(current.id),strength:g.count/max,selected:g.id===current.part});links.push({from:current.id,to:g.id,kind:'containment',score:35});}
    const storageTypes=(detail.globe_summary?.dtypes||[]).slice(0,3),focusedType=detail.globe_summary?.dtypes.find(([type])=>'storage:'+type===current.storage);if(focusedType&&!storageTypes.includes(focusedType))storageTypes.splice(2,1,focusedType);
    for(const [type,count]of storageTypes){const id='storage:'+type;rows.push({id,kind:'storage',label:type+' · '+count+' stored tensors',shortLabel:type+' ×'+count,color:'amber',strength:count/Math.max(1,detail.globe_summary.tensor_count),selected:current.storage===id});links.push({from:current.id,to:id,kind:'containment',score:25});}
   }
  }
  orbit.set(rows,links,current.view,{anchorId:current.id||'catalog'});
  key.replaceChildren();for(const [i,n]of rows.entries()){const b=button((n.selected?'● ':n.kind==='model'?rows.filter(r=>r.kind==='model').indexOf(n)+1+' · ':'')+n.label,()=>n.kind==='model'?select(n.id):visit({...current,view:n.kind==='storage'?'storage':'inside',part:n.kind==='component'?n.id:null,storage:n.kind==='storage'?n.id:null}));b.dataset.color=n.color;key.append(b);}
  caption.textContent=chosen?'Selected pattern: '+chosen.count+' '+chosen.unit+'. Holder percentages compare this pattern’s occurrence coverage, not whole-model similarity.':current.id?'Outer holder: models. Within the sphere: recorded structure and tensor storage. Select a part to follow its connections.':`${matching().length} matching models · ${rows.length} shown on the holder. Choose a model to reveal its internal evidence.`;
 }
 function heading(){const n=nodes.get(current.id),task=detail?.task_evidence?.[0];panel.replaceChildren(el('p',`${n.format.toUpperCase()} · ${n.tensors.toLocaleString()} tensors`,'atlas-kicker'),el('h3',n.label),el('p',task?`${task.declared_task||task.task} · ${task.basis==='declared'?'declared task':'inferred from recorded input/output shapes'}`:n.task?`${n.task} · declared task`:n.architecture.join(' / ')||'Task not recorded','note'));panel.querySelector('h3').tabIndex=-1;if(task?.basis==='inferred'){const why=el('details');why.append(el('summary','Why this task is inferred'),el('p',task.reason));panel.append(why);}}
 function peerButton(p,kind='structure'){const b=button(null,()=>select(p.id),'atlas-related');b.dataset.peerId=p.id;b.dataset.score=p.score??p.coverage;b.dataset.color=color(p.id);b.style.setProperty('--strength',String((p.score??p.coverage??0)/100));b.append(el('span',short(nodes.get(p.id)?.label||p.label)),el('strong',kind==='shared'?(p.occurrences!=null?quantity(p.occurrences,'occurrences'):p.matched+'/'+p.total+' records'):pct(p.score)));return b;}
 function pagination(count,size){if(count<=size)return;const nav=el('div',null,'atlas-actions'),prev=button('Previous groups',()=>visit({...current,page:current.page-1,part:null})),next=button('Next groups',()=>visit({...current,page:current.page+1,part:null}));prev.disabled=current.page===0;next.disabled=(current.page+1)*size>=count;nav.append(prev,el('span',`${current.page+1} / ${Math.ceil(count/size)}`),next);panel.append(nav);}
 function renderPanel(){
  if(!current.id){const all=matching();panel.replaceChildren(el('p','VISUAL SEARCH','atlas-kicker'),el('h3',`${all.length} ${all.length===1?'model':'models'} to explore`),el('p','Choose a model. Follow an internal structure to other models that share it. Back returns to where you were.','note'));const list=el('div',null,'atlas-example-list');for(const n of all.slice(current.page*MODELS,(current.page+1)*MODELS))list.append(button(n.label,()=>select(n.id)));panel.append(list);pagination(all.length,MODELS);if(!all.length)panel.append(el('p','Try another name or choose All groups.'));return;}
  heading();if(error){panel.append(el('p','Model evidence could not load.'),button('Retry model',()=>apply({...current})));return;}if(!detail){panel.append(el('p','Loading model evidence…'));return;}
  if(current.view==='storage'){renderStorage();return;}if(current.part){renderPart();return;}if(current.view==='inside'){renderParts();return;}if(current.view==='lineage'){renderLineage();return;}
  const stats=el('div',null,'atlas-facts'),summary=detail.globe_summary;
  for(const [value,label]of [[detail.components.kind==='graph'?detail.components.count:detail.components.groups.length,detail.components.kind==='graph'?'serialized operators':'named groups'],[summary?.tensor_count,'stored tensor records']]){const row=el('div');row.append(el('strong',Number(value||0).toLocaleString()),el('span',label));stats.append(row);}panel.append(stats);
  const actions=el('div',null,'atlas-actions');actions.append(button('Explore internal structure',()=>visit({...current,view:'inside'}),'primary'),button('Use as comparison query',()=>navigate(()=>onQuery(current.id))));panel.append(actions);
  if(onEvidence)panel.append(button('Inspection & BOM',()=>onEvidence(current.id)));
  panel.append(el('h4','Closest recorded structures'),el('p','Select a model to continue exploring. Compare opens the detailed evidence separately.','note'));
  for(const n of detail.neighbors){const row=el('div',null,'atlas-peer-row'),compare=button('Compare',()=>navigate(()=>onCompare(current.id,n.id)));compare.setAttribute('aria-label','Compare with '+nodes.get(n.id).label);row.append(peerButton(n),compare);panel.append(row);}
  if(!detail.neighbors.length)panel.append(el('p','No shared features under this metric in the catalog.','note'));
  panel.append(el('p',(detail.basis==='skeleton'?'Compute-skeleton':'Tensor name/shape')+' overlap supports retrieval, not ancestry or weight equality.','note'));
  if(declarations().length){panel.append(el('h4','Publisher-declared lineage'),el('p',declarations().map(d=>d.child===current.id?d.parent_repository+' → this model':'This model → '+nodes.get(d.child).label).join(' · '),'note'),button('Explore lineage connections',()=>visit({...current,view:'lineage'})));}
  const page=el('a','Open model evidence ↗');page.href=modelPagePath(nodes.get(current.id).label);panel.append(page);
 }
 function renderParts(){const p=detail.components;panel.append(el('h4',p.label),el('p',p.kind==='graph'?'Kernel size, stride and recurrence describe the recorded computation. Select a pattern to find where it also appears.':'Groups follow stored tensor names. Select a group to find matching names and shapes in other models.','note'));const list=el('div',null,'atlas-component-list');
  for(const g of p.groups.slice(current.page*PAGE,(current.page+1)*PAGE)){const b=button(null,()=>visit({...current,part:g.id}),'atlas-component');b.dataset.componentId=g.id;b.append(el('strong',g.label),el('small',g.descriptor||g.context||'', 'atlas-descriptor'),el('span',quantity(g.count,g.unit)));list.append(b);}panel.append(list);pagination(p.groups.length,PAGE);panel.append(el('p',p.boundary,'note'));
 }
 function renderPart(){const g=part();if(!g)return;panel.append(el('h4',g.label),el('p',quantity(g.count,g.unit),'atlas-storage-total'),el('p',g.descriptor||detail.components.boundary,'note'));if(g.context)panel.append(el('p',g.context,'note'));
  const evidence=el('details');evidence.append(el('summary','Recorded locations and attributes'));if(g.locations)evidence.append(el('p',g.locations.map(id=>'#'+id).join(', ')));for(const example of g.examples){evidence.append(el('p',example.name?`${example.name} · [${example.shape.join(' × ')}] · ${example.dtype}`:`#${example.id} ${example.op}`));for(const p of example.properties||[])evidence.append(el('small',p.field+': '+p.value));}panel.append(evidence,el('h4','Models sharing this structure'));const peers=el('div',null,'atlas-shared');for(const p of shared.slice(0,8))peers.append(peerButton(p,'shared'));peers.append(el('p',`${shared.length} models share these recorded features. ${detail.components.kind==='graph'?'Counts describe overlapping patterns, not independent blocks.':'Name/shape correspondence does not establish equal weights.'}`,'note'));panel.append(peers);
 }
 function renderStorage(){const s=detail.globe_summary;panel.append(el('h4',s.basis==='serialized_constants'?'Serialized constants':'Stored tensor records'),el('p',s.tensor_count.toLocaleString()+' records','atlas-storage-total'));if(s.selected_file_count>1)panel.append(el('p',`Combined inventory across ${s.selected_file_count} selected files; may include variants.`,'note'));for(const [type,count]of s.dtypes){const row=button(null,()=>visit({...current,storage:'storage:'+type}),'atlas-storage-row');row.setAttribute('aria-pressed',String(current.storage==='storage:'+type));row.append(el('strong',type),el('span',count.toLocaleString()));panel.append(row);}panel.append(el('p',s.logical_bytes===null?'Payload size is not fully known.':BigInt(s.logical_bytes).toLocaleString()+' logical payload bytes.','note'),el('p',s.boundary,'note'));}
 function renderLineage(){panel.append(el('h4','Publisher-declared lineage'),el('p','Dashed connections follow model-card declarations. The sphere stays in place as you follow a base or derivative.','note'));
  for(const [label,rows,parent]of [['Declared bases',atlas.declarations.filter(d=>d.child===current.id),true],['Declared derivatives',atlas.declarations.filter(d=>d.parents.includes(current.id)),false]]){const section=el('section',null,'atlas-lineage-group');section.append(el('h4',label));if(!rows.length)section.append(el('p','No declaration recorded.','note'));for(const d of rows){const ids=parent?d.parents:[d.child];for(const id of ids)section.append(button(nodes.get(id).label,()=>visit({...empty(),id,view:'lineage'}),'atlas-related'));if(!ids.length)section.append(el('p',d.parent_repository+' · repository not indexed'));section.append(el('small','Publisher relation: '+d.relation+(parent?' · exact parent file/revision unspecified':'')));if(/^https:\/\//.test(d.source||'')){const a=el('a','Declaration source ↗');a.href=d.source;section.append(a);}}panel.append(section);}panel.append(el('p','Declarations are not verified historical derivation.','note'));
 }
 async function navigate(action){checkpoint();const controls=[...panel.querySelectorAll('button')];controls.forEach(b=>b.disabled=true);try{await action();}catch(e){live.textContent=e.message;}finally{controls.forEach(b=>b.disabled=false);}}
 let lastWidth=0,resizeFrame=0;const resize=new ResizeObserver(entries=>{const width=entries[0].contentRect.width;if(!disposed&&width>0&&Math.abs(width-lastWidth)>1){lastWidth=width;cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{if(!disposed)draw();});}});resize.observe(globe);
 search.oninput=()=>{current={...empty(),term:search.value.trim()};serial++;detail=null;root.removeAttribute('data-selected-model');root.setAttribute('aria-busy','false');render();live.textContent=matching().length+' models visible in the sphere.';onSearch(search.value);};
 root.onkeydown=e=>{if(e.key==='Escape'&&!['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)){e.preventDefault();if(cursor>0)travel(-1);else if(current.id)void visit({...empty(),id:current.id});}};
 render();
 return {select,restore,filter(value){if(!current.id&&current.term===value.trim())return;serial++;current={...empty(),term:value.trim()};detail=null;error=null;root.removeAttribute('data-selected-model');root.setAttribute('aria-busy','false');search.value=value;render();},selected:()=>current.id,destroy(){disposed=true;serial++;resize.disconnect();cancelAnimationFrame(resizeFrame);orbit.destroy();root.onkeydown=null;root.replaceChildren();}};
}
