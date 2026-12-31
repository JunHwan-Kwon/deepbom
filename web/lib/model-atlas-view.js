import {atlasRelationships,minimumStrength,strongRelations,displayedStrength} from './model-atlas-relationships.js';
import {modelOrbit} from './model-atlas-orbit.js';
import {RELATIONS} from './model-atlas-topology.js';
import {modelPagePath} from './model-presentation.js';
const el=(tag,copy,cls)=>{const n=document.createElement(tag);if(copy!=null)n.textContent=copy;if(cls)n.className=cls;return n;};
const button=(label,action,cls)=>{const b=el('button',label,cls);b.type='button';b.onclick=action;return b;};
const short=value=>value.split('/').at(-1),pct=value=>!Number.isFinite(value)?'Not assessed':value>0&&value<.1?'<0.1%':value<100&&value>=99.95?'<100%':value.toFixed(1)+'%';
const PAGE=8,MODELS=12,DEFAULT_THRESHOLD=5;
const quantity=(count,unit)=>count+' '+(count===1?unit.replace(/s$/,''):unit);
const empty=()=>({id:null,view:'models',part:null,storage:null,relation:null,page:0,group:'',term:'',threshold:DEFAULT_THRESHOLD,scale:'absolute'});
export function atlasHash(s){
 const p=new URLSearchParams();if(s.id)p.set('atlas',s.id);else p.set('catalog','');
 for(const k of ['view','part','storage','relation','page','group','term','threshold','scale'])if((k==='threshold'?s[k]!=null&&s[k]!==DEFAULT_THRESHOLD:s[k])&&!(k==='scale'&&s[k]==='absolute')&&!(k==='view'&&s[k]==='models'))p.set(k,String(s[k]));
 return '#'+p.toString().replace(/^catalog=/,'catalog');
}
export function atlasLocation(hash=location.hash){
 const p=new URLSearchParams(hash.slice(1)),saved=history.state?.deepbomAtlas;
 const s={...empty(),id:p.get('atlas'),view:p.get('view')||'models',part:p.get('part'),storage:p.get('storage'),relation:p.get('relation'),page:Number(p.get('page')||0),group:p.get('group')||'',threshold:minimumStrength(p.get('threshold')??DEFAULT_THRESHOLD),scale:p.get('scale')==='relative'?'relative':'absolute',term:p.get('term')||(!p.get('atlas')?new URL(location.href).searchParams.get('q')||'':'')};
 return saved?.hash===hash?{...s,key:saved.key,pose:saved.pose}:s;
}
export function writeAtlasLocation(id,state,{replace=false}={}){
 if(history.state?.deepbomComparison)return; // The parent comparison owns this history entry.
 const url=new URL(location.href);url.hash=atlasHash(state);if(!id){if(state.term)url.searchParams.set('q',state.term);else url.searchParams.delete('q');}const value={...history.state,deepbomAtlas:{key:state.key,pose:state.pose,hash:url.hash}};
 history[replace?'replaceState':'pushState'](value,'',url);
}

/** A single scene, with an evidence inspector and a reversible exploration trail. */
export function mountModelAtlas(root,{atlas,request,onQuery,onCompare,onSelect=()=>{},onTravel=null,onEvidence=null,modelPage=()=>null,inspectionSummary=null,searchRecords=null,onSearch=()=>{}}){
 const network=atlasRelationships(atlas);
 const evidence=new Map(atlas.topology.nodes.map(n=>[n.id,n])),angles=new Map(atlas.topology.layout.map(n=>[n.id,n.angle]));
 const nodes=new Map(atlas.nodes.map(n=>[n.id,n])),cache=new Map(),peerCache=new Map(),trail=[];
 let hoveredPeer=null,preview=null,current=empty(),cursor=-1,detail=null,shared=[],serial=0,disposed=false,sequence=0,error=null;
 let hoverDetail=null,hoverId=null,hoverSerial=0;
 const loadModel=id=>{if(!cache.has(id))cache.set(id,request('atlas-model',{id}).catch(e=>{cache.delete(id);throw e;}));return cache.get(id);};
 async function hoverModel(id){
  if(id===hoverId)return;hoverId=id;const token=++hoverSerial;
  if(!id){hoverDetail=null;draw();return;}
  if(!cache.has(id)){await new Promise(r=>setTimeout(r,80));if(disposed||token!==hoverSerial)return;}
  try{const result=await loadModel(id);if(disposed||token!==hoverSerial)return;hoverDetail=result;draw();}catch{/* Selection offers retry; previews never replace the selected evidence. */}
 }
 const fresh=()=>({...empty(),threshold:current.threshold,scale:current.scale});
 root.replaceChildren();root.className='model-atlas';
 const top=el('div',null,'atlas-toolbar'),searchLabel=el('label','Find in the sphere'),search=el('input');search.type='search';search.placeholder='Model name or architecture';search.setAttribute('aria-label','Find a model in the atlas');searchLabel.append(search);
 const modes=el('div',null,'atlas-modes');modes.setAttribute('role','group');modes.setAttribute('aria-label','Evidence lens');
 const lenses=new Map();for(const [id,label]of [['models','Relations'],['inside','Inside model'],['lineage','Lineage']]){const b=button(label,()=>visit({...current,view:id,part:null,storage:null,relation:null,page:0}));lenses.set(id,b);modes.append(b);}top.append(searchLabel,modes);root.append(top);
 const groups=el('div',null,'atlas-filters'),groupSelect=el('select'),filters=new Map();groupSelect.className='atlas-group-select';groupSelect.setAttribute('aria-label','Filter atlas model group');
 for(const g of [{id:'',label:'All',count:atlas.nodes.length},...atlas.groups]){groupSelect.add(new Option(`${g.label} · ${g.count}`,g.id));const b=button(`${g.label} ${g.count}`,()=>visit({...fresh(),term:current.term,group:g.id}));b.dataset.color=g.color||'slate';filters.set(g.id,b);groups.append(b);}groupSelect.onchange=()=>visit({...fresh(),term:current.term,group:groupSelect.value});root.append(groups,groupSelect);
 const journey=el('nav',null,'atlas-journey');journey.setAttribute('aria-label','Exploration history');
 const back=button('← Back',()=>travel(-1)),forward=button('Forward →',()=>travel(1)),crumbs=el('div',null,'atlas-breadcrumbs');back.dataset.atlasBack='';forward.dataset.atlasForward='';journey.append(back,forward,crumbs);root.append(journey);
 const content=el('div',null,'atlas-content'),chart=el('div',null,'atlas-chart'),panel=el('section',null,'atlas-panel');panel.setAttribute('aria-label','Selected model and its evidence');
 const globe=document.createElementNS('http://www.w3.org/2000/svg','svg');globe.classList.add('atlas-svg','atlas-orbit');globe.setAttribute('role','group');globe.setAttribute('aria-label','Model evidence sphere. Drag to rotate; arrows move; Enter explores; Shift and wheel rotates. Drag the outer ring to browse models. Blank-space click releases selection; Escape goes back.');
 const story=el('div',null,'atlas-story'),storyTitle=el('strong'),storyCopy=el('span'),storyLinks=el('div',null,'atlas-facing-links');let facing=null;const explore=button('Explore this connection',()=>{if(facing)activate(facing);});story.append(storyTitle,storyCopy,explore,storyLinks);
 const motion=button('Pause motion',()=>orbit.toggle());motion.dataset.atlasMotion='';
 const activate=n=>n.kind==='model'?select(n.id):n.kind==='evidence'?visit({...fresh(),relation:n.id}):visit({...current,relation:null,view:n.kind==='storage'?'storage':'inside',part:n.kind==='component'?n.id:null,storage:n.kind==='storage'?n.id:null});
 function showFacing(topic){
  if(!topic)return;facing=topic.kind==='model'?topic:evidence.get(topic.id);if(!facing)return;story.dataset.color=facing.color;story.dataset.facing=facing.id;storyLinks.replaceChildren();
  storyTitle.textContent=(facing.kind==='model'?'At the model-ring marker · ':'Facing · ')+facing.label;
  if(facing.kind==='model'){const m=nodes.get(facing.id);storyCopy.textContent=`${m.format.toUpperCase()} · ${m.tensors.toLocaleString()} recorded tensors. Open its relationships or drag this model into the globe to inspect its parts.`;explore.textContent='Explore this model';}
  else{storyCopy.textContent=topic.description||network.topics.find(n=>n.id===facing.id)?.description||`${facing.members.length} indexed models record this evidence.`;explore.textContent='Explore this feature';
   for(const m of facing.members.slice(0,3))storyLinks.append(button(short(nodes.get(m.id).label),()=>select(m.id)));
   const connections=strongRelations(atlas.topology.edges.filter(e=>e.from===facing.id||e.to===facing.id),strength()).sort((a,b)=>b.score-a.score).slice(0,2);
   for(const e of connections){const other=evidence.get(e.from===facing.id?e.to:e.from);storyLinks.append(button(other.label+' · '+e.shared+' shared models',()=>activate(other)));}
  }
 }
 const browse=()=>{if(current.id||current.relation)void visit({...fresh(),term:current.term,group:current.group},true);};
 const orbit=modelOrbit(globe,{activate,onHover:hoverModel,onTopic:showFacing,onBrowse:browse,onRest:checkpoint,onDrop:(n,target)=>{if(n.kind==='model'&&target==='inside')void visit({...fresh(),id:n.id,view:'inside'},true);else if(n.kind==='evidence')activate(n);else if(n.kind==='component'&&n.owner)void visit({...fresh(),id:n.owner,view:'inside',part:n.id},true);},onMotion:running=>{motion.textContent=running?'Pause motion':'Resume motion';motion.disabled=matchMedia('(prefers-reduced-motion:reduce)').matches;}});
 story.onpointerenter=story.onfocusin=()=>orbit.pause();
 const key=el('div',null,'atlas-orbit-key'),controls=el('div',null,'atlas-orbit-controls'),rotateTarget=el('select');rotateTarget.setAttribute('aria-label','Rotate globe or model ring');rotateTarget.add(new Option('Rotate globe','globe'));rotateTarget.add(new Option('Rotate model ring','ring'));controls.append(motion,rotateTarget,button('↶ Rotate',()=>orbit.rotate(-.5,rotateTarget.value)),button('Rotate ↷',()=>orbit.rotate(.5,rotateTarget.value)),button('Reset view',()=>orbit.reset()),button('All models',()=>visit(fresh())));
 const jump=el('select');jump.setAttribute('aria-label','Choose any model');jump.add(new Option('Choose any of '+atlas.nodes.length+' models',''));for(const n of atlas.nodes)jump.add(new Option(n.label,n.id));jump.onchange=()=>jump.value&&select(jump.value);controls.append(jump);
 const peek=button('View selected evidence ↓',()=>panel.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'}),'atlas-mobile-evidence');
 const thresholdBox=el('div',null,'atlas-threshold'),thresholdLabel=el('div',null,'atlas-threshold-control'),thresholdName=el('label'),thresholdValue=el('output'),threshold=el('input'),thresholdInfo=el('p'),thresholdNote=el('small');
 threshold.id=(root.id||'model-atlas')+'-strength';thresholdName.htmlFor=threshold.id;thresholdValue.setAttribute('for',threshold.id);thresholdValue.setAttribute('aria-live','off');threshold.type='range';threshold.min='0';threshold.max='100';threshold.step='1';threshold.setAttribute('aria-label','Minimum relationship strength');
 thresholdLabel.append(thresholdName,thresholdValue,threshold);thresholdBox.append(thresholdLabel,thresholdInfo,thresholdNote);thresholdBox.append(button('Show all',()=>visit({...current,threshold:0})));chart.append(thresholdBox);
 const scaleModes=el('div',null,'atlas-modes atlas-line-scale');scaleModes.setAttribute('role','group');scaleModes.setAttribute('aria-label','Connection line scale');const scaleButtons=new Map();for(const value of ['absolute','relative']){const b=button(value==='absolute'?'Absolute':'Relative',()=>visit({...current,scale:value}));scaleButtons.set(value,b);scaleModes.append(b);}thresholdLabel.insertBefore(scaleModes,threshold);
 for(const [value,b]of scaleButtons)b.title=value==='absolute'?'Line width and tone use the fixed 0–100% scale.':'Line width and tone use the strongest visible connection. Scores and threshold remain absolute.';
 const caption=el('p',null,'atlas-caption');chart.append(globe,thresholdBox,story,key,controls,peek,caption,el('p','Drag the globe to browse features; drag the outer ring to browse models. Shift + wheel rotates either area. Drag a model inside for its parts, or a feature toward the ring for related models. Blank-space click releases selection; Back restores it.','atlas-gesture-help'));content.append(chart,panel);root.append(content);
 const live=el('p',null,'atlas-status');live.setAttribute('role','status');live.setAttribute('aria-live','polite');root.append(live);
 const legend=el('details',null,'atlas-legend');legend.append(el('summary','How to read this sphere'));
 for(const [kind,label]of [['declared','Dashed: publisher-declared parent → child'],['arithmetic','Solid: recorded weight comparison'],['structure','Dotted: structural similarity; stronger color means greater overlap'],['shared','Short dashes: selected-pattern coverage across models'],['membership','Curved ribbons: shared recorded features or storage types, not a similarity score'],['cooccurrence','Faint links: evidence types co-occurring in indexed models'],['containment','Fine links: evidence within the selected model']]){const n=el('p',label);n.dataset.kind=kind;legend.append(n);}legend.append(el('p','Ribbons connect evidence. Strength filters the named metric. Positions organize membership, not learned embeddings or ancestry.'));root.append(legend);
 const color=id=>atlas.groups.find(g=>g.id===nodes.get(id)?.group)?.color||'slate';
 const declarations=()=>atlas.declarations.filter(d=>d.child===current.id||d.parents.includes(current.id));
 const matching=()=>{const ids=current.term&&searchRecords?new Set(searchRecords(current.term).map(n=>n.id)):null;return atlas.nodes.filter(n=>(!current.group||n.group===current.group)&&(!current.term||(ids?ids.has(n.id):current.term.toLowerCase().split(/\s+/).every(w=>(n.label+' '+n.architecture.join(' ')).toLowerCase().includes(w)))));};
 const part=()=>detail?.components.groups.find(g=>g.id===current.part);
 const normalize=s=>({...empty(),...s,relation:evidence.has(s.relation)?s.relation:null,id:nodes.has(s.id)?s.id:null,part:s.view==='inside'?s.part:null,storage:s.view==='storage'?s.storage:null,view:['models','inside','lineage','storage'].includes(s.view)?s.view:'models',page:Math.max(0,Math.floor(Number(s.page)||0)),group:atlas.groups.some(g=>g.id===s.group)?s.group:'',threshold:minimumStrength(s.threshold??DEFAULT_THRESHOLD),scale:s.scale==='relative'?'relative':'absolute',term:String(s.term||'').slice(0,4096)});
 function checkpoint(){if(cursor<0)return;current.pose=orbit.pose();trail[cursor]={...current};onSelect(current.id,current,{replace:true});}
 async function visit(next,keepPose=false){orbit.pause();const s=normalize(next);if(atlasHash(s)===atlasHash(current))return;const orient=s.id&&s.id!==current.id,filterOnly=atlasHash({...s,threshold:current.threshold,scale:current.scale})===atlasHash(current);checkpoint();s.key='atlas-'+Date.now().toString(36)+'-'+ ++sequence;s.pose=filterOnly||keepPose?orbit.pose():null;trail.splice(cursor+1);trail.push(s);cursor=trail.length-1;onSelect(s.id,s);return apply(s,orient);}
 async function restore(s){s=normalize(s);if(current.key&&s.key===current.key&&atlasHash(current)===atlasHash(s))return;
  const index=trail.findIndex(n=>n.key&&n.key===s.key);if(index>=0){cursor=index;s={...s,pose:trail[index].pose||s.pose};}else{if(!s.key)s.key='atlas-'+Date.now().toString(36)+'-'+ ++sequence;trail.splice(cursor+1);trail.push(s);cursor=trail.length-1;onSelect(s.id,s,{replace:true});}return apply(s);
 }
 function travel(delta){if(cursor+delta<0||cursor+delta>=trail.length)return;checkpoint();if(onTravel){onTravel(delta);return;}cursor+=delta;onSelect(trail[cursor].id,trail[cursor],{replace:true});void apply(trail[cursor]);}
 function select(id,{navigate=true}={}){if(!nodes.has(id))return Promise.resolve();const s={...fresh(),id};return navigate?visit(s):restore(s);}
 async function apply(s,orient=false,keepQuery=false){
  hoverSerial++;hoverId=null;hoverDetail=null;preview=null;const token=++serial,previous=current.id;if(s.id||s.relation||s.term||s.group)orbit.pause();current={...s};shared=[];error=null;if(!keepQuery)search.value=current.term;groupSelect.value=current.group;
  if(current.id!==previous)detail=null;root.toggleAttribute('data-loading',Boolean(current.id&&!detail));root.setAttribute('aria-busy',String(Boolean(current.id)));
  if(current.id)root.dataset.selectedModel=current.id;else{delete root.dataset.selectedModel;detail=null;}
  render();if(!current.id){root.setAttribute('aria-busy','false');if(current.pose)orbit.restore(current.pose);else if(current.relation)await orbit.focus(current.relation);return;}
  try{
   const result=await loadModel(current.id);if(disposed||token!==serial)return;detail=result;
   if(current.part&&!part()){current.part=null;live.textContent='That structure is not in this snapshot. Showing the model.';}
   if(current.part){const id=current.id,component=current.part,key=id+'|'+component;if(!peerCache.has(key))peerCache.set(key,request('atlas-component',{id,component}).catch(e=>{peerCache.delete(key);throw e;}));render();const peers=await peerCache.get(key);if(disposed||token!==serial)return;shared=peers.peers;}
   if(current.view==='storage'&&!detail.globe_summary?.dtypes.some(([type])=>'storage:'+type===current.storage))current.storage=null;
   render();if(current.pose)orbit.restore(current.pose);else if(current.relation||current.part||current.storage)await orbit.focus(current.relation||current.part||current.storage);else if(orient)await orbit.focus('relation:'+(detail.basis==='skeleton'?'structure':'tensor'));
   if(disposed||token!==serial)return;live.textContent=current.part?`${shared.length} models share ${part().label}.`:current.view==='storage'?'Stored tensor inventory selected.':`${nodes.get(current.id).label}. ${detail.neighbors.length} structural neighbors; ${detail.components.groups.length} internal groups.`;
  }catch(e){if(!disposed&&token===serial){error=e;render();live.textContent='Evidence could not load. Retry or choose another model.';}}
  finally{if(!disposed&&token===serial){root.removeAttribute('data-loading');root.setAttribute('aria-busy','false');}}
 }
 function render(){
  jump.value=current.id||'';for(const [value,b]of scaleButtons)b.setAttribute('aria-pressed',String(current.scale===value));
  for(const [id,b]of lenses){b.disabled=id!=='models'&&!current.id;b.setAttribute('aria-pressed',String(current.view===id));}for(const [id,b]of filters)b.setAttribute('aria-pressed',String(current.group===id));
  back.disabled=cursor<=0;forward.disabled=cursor+1>=trail.length;crumbs.replaceChildren(button('Catalog',()=>visit(fresh())));
  if(!current.id&&current.relation)crumbs.append(el('span','/'),el('strong',evidence.get(current.relation).label));
  if(current.id){crumbs.append(el('span','/'),button(short(nodes.get(current.id).label),()=>visit({...fresh(),id:current.id})));if(current.view!=='models')crumbs.append(el('span','/'),button(current.view==='lineage'?'Declared lineage':current.view==='storage'?'Tensor storage':'Internal structure',()=>visit({...current,part:null,storage:null})));if(current.relation)crumbs.append(el('span','/'),el('strong',evidence.get(current.relation).label));if(part())crumbs.append(el('span','/'),el('strong',part().examples?.[0]?.op||part().label));}
  draw();renderPanel();peek.hidden=!current.id;peek.textContent=current.id?'Evidence · '+short(nodes.get(current.id).label)+' ↓':'View evidence ↓';
 }
 function relationPeers(){
  const r=evidence.get(current.relation);if(!r)return detail?.neighbors||[];
  if(r.hub&&current.id&&['structure','tensor'].includes(r.type))return detail?.relations[r.type]||[];
  if(r.hub&&current.id&&r.type==='declared'){const ids=new Set();for(const d of declarations())for(const id of [d.child,...d.parents])if(id!==current.id)ids.add(id);return [...ids].map(id=>({id}));}
  if(r.hub&&current.id&&r.type==='arithmetic')return atlas.comparisons.filter(c=>c.from===current.id||c.to===current.id).map(c=>({id:c.from===current.id?c.to:c.from,status:c.status}));
  const members=r.hub&&current.id?[...new Map(atlas.topology.nodes.filter(c=>!c.hub&&c.type===r.type&&c.members.some(m=>m.id===current.id)).flatMap(c=>c.members).map(m=>[m.id,m])).values()]:r.members;
  return members.filter(m=>m.id!==current.id).map(m=>({...m,label:nodes.get(m.id).label,valueLabel:r.hub||r.type==='storage'?'Recorded':quantity(m.count,r.unit||(r.type==='structure'?'operators':r.type==='tensor'?'named tensors':'records'))}));
 }
 const strength=()=>preview??current.threshold;
 function scoredScope(){
  if(hoverDetail)return {label:hoverDetail.basis==='skeleton'?'Compute-skeleton overlap':'Tensor name/shape overlap',rows:hoverDetail.neighbors,field:'score',note:'Preview: '+nodes.get(hoverDetail.id).label+'. Click for details; similarity is not ancestry.'};
  const r=evidence.get(current.relation);
  if(current.part)return {label:'Selected-pattern coverage',rows:shared,field:'coverage',note:'Matched occurrences / selected-pattern occurrences. This is not whole-model similarity.'};
  if(current.id&&current.view==='models'&&(!r||r.hub&&['structure','tensor'].includes(r.type))){
   const basis=r?(r.type==='structure'?'skeleton':'tensor'):detail?.basis,coverage=detail?.coverage?.[basis];
   return {label:basis==='skeleton'?'Compute-skeleton overlap':'Tensor name/shape overlap',rows:relationPeers(),field:'score',note:coverage?`${coverage.assessed} assessed · ${coverage.zero} with no overlap · ${coverage.not_assessed} not assessed. Similarity is not ancestry.`:'Loading comparison evidence…'};
  }
  if(!current.id||r)return {cooccurrence:true,label:'Evidence co-occurrence',rows:atlas.topology.edges.filter(e=>!r||e.from===r.id||e.to===r.id),field:'score',note:'Jaccard: shared models / models with either feature. Membership and declarations stay visible.'};
  return {label:'Relationship strength',rows:[],field:'score',disabled:true,note:'Choose Relations or an internal pattern to filter scored connections.'};
 }
 const visiblePeers=()=>{const rows=current.part?shared:relationPeers();return strongRelations(rows,strength(),current.part?'coverage':'score').concat(rows.filter(p=>!Number.isFinite(p.score)&&!Number.isFinite(p.coverage)));};
 function renderThreshold(){
  const scope=scoredScope(),value=strength(),visible=strongRelations(scope.rows,value,scope.field).length;
  thresholdName.textContent=scope.label;thresholdValue.textContent=value?`≥ ${value}%`:'All overlaps';threshold.value=value;threshold.disabled=Boolean(scope.disabled||current.id&&!detail);
  threshold.setAttribute('aria-valuetext',`${value}% minimum ${scope.label}`);threshold.style.setProperty('--threshold',value+'%');
  thresholdInfo.textContent=`${visible} of ${scope.rows.length} scored connections meet the threshold${current.id&&current.view==='models'&&!current.relation?' · top six drawn; hover a row to trace its connection':''}`;thresholdNote.textContent=scope.note+' Candidate lists remain available below the line threshold.';thresholdInfo.dataset.visible=visible;thresholdInfo.dataset.total=scope.rows.length;
 }
 let thresholdFrame=0;
 threshold.oninput=()=>{orbit.pause();preview=minimumStrength(threshold.value);cancelAnimationFrame(thresholdFrame);thresholdFrame=requestAnimationFrame(()=>{render();});};
 threshold.onchange=()=>{cancelAnimationFrame(thresholdFrame);const value=minimumStrength(threshold.value);preview=null;void visit({...current,threshold:value});};
 function appendPeers(rows,make=(p)=>peerButton(p),container=panel,limit=MODELS){
  rows.slice(0,limit).forEach(p=>container.append(make(p)));
  if(rows.length>limit){const more=el('details',null,'atlas-more-relations');more.append(el('summary',`Show ${rows.length-limit} more connections`));rows.slice(limit).forEach(p=>more.append(make(p)));container.append(more);}
 }
 function draw(){
  const scene=hoverDetail?{...current,id:hoverDetail.id,view:'models',part:null,storage:null,relation:null}:current,record=hoverDetail||detail;
  const chosen=hoverDetail?null:part(),r=evidence.get(scene.relation),peers=hoverDetail?strongRelations(hoverDetail.neighbors,strength()):visiblePeers(),ids=new Set(peers.map(p=>p.id)),matches=new Set(matching().map(n=>n.id)),links=[];
  const rows=atlas.nodes.map(n=>({id:n.id,kind:'model',angle:angles.get(n.id),label:n.label,shortLabel:n.short_label||short(n.label),color:color(n.id),selected:n.id===current.id,related:ids.has(n.id),muted:!matches.has(n.id)}));
  rows.push(...atlas.topology.nodes.map(n=>({...n,selected:n.id===scene.relation||n.id===scene.storage,strength:n.members.length/atlas.nodes.length})));
  if(!scene.id)links.push(...network.links);
  const route=(from,to,type,score,via=[],kind=type)=>links.push({from,to,kind,score,via,color:RELATIONS.find(x=>x[0]===type)?.[2]||'blue'});
  if(scene.id&&!scene.part&&!scene.storage){
   const type=r?.type||(record?.basis==='tensor'?'tensor':'structure'),hub='relation:'+type,via=r&&!r.hub?[hub,r.id]:[hub];
   if(!['declared','arithmetic'].includes(type))for(const p of r?peers:peers.filter((p,i)=>i<6||p.id===hoveredPeer)){const source=r&&!r.members.some(m=>m.id===scene.id)?r.id:scene.id;route(source,p.id,type,p.score,r?via.filter(id=>id!==source):[],Number.isFinite(p.score)?type:'membership');}
   if(!r||r.type==='declared')for(const d of atlas.declarations.filter(d=>d.child===scene.id||d.parents.includes(scene.id)))for(const parent of d.parents)route(parent,d.child,'declared',undefined,['relation:declared']);
   if(!r||r.type==='arithmetic')for(const c of atlas.comparisons)if(c.from===scene.id||c.to===scene.id)route(c.from,c.to,'arithmetic',undefined,['relation:arithmetic']);
  }else if(r&&!scene.id)for(const p of peers)route(r.id,p.id,r.type,undefined,[],'membership');
  const context=strongRelations(atlas.topology.edges.filter(e=>!r||e.from===r.id||e.to===r.id),scoredScope().cooccurrence?strength():75);
  for(const e of scene.id&&!r?[]:context)links.push({...e,kind:'cooccurrence',color:'slate'});
  for(const n of atlas.topology.nodes)if(!n.hub&&(r?.id===n.id||r?.id==='relation:'+n.type))route('relation:'+n.type,n.id,'containment');
  if(record&&['inside','storage'].includes(scene.view)){
   const parts=record.components;scene.page=Math.min(scene.page,Math.max(0,Math.ceil(parts.groups.length/PAGE)-1));let shown=parts.groups.slice(scene.page*PAGE,(scene.page+1)*PAGE);if(chosen&&!shown.includes(chosen))shown=[chosen,...shown.slice(0,PAGE-1)];
   for(const g of shown){rows.push({id:g.id,kind:'component',owner:scene.id,xyz:g.xyz,label:g.label+' · '+quantity(g.count,g.unit),shortLabel:(g.examples?.[0]?.op||g.label.split('.').slice(-2).join('.'))+' ×'+g.count,color:parts.kind==='graph'?'blue':'violet',selected:g.id===scene.part});route(scene.id,g.id,'containment',undefined,['relation:'+(parts.kind==='graph'?'structure':'tensor')]);}
   if(chosen)for(const p of peers)route(chosen.id,p.id,'shared',p.coverage);
   for(const [type,count]of record.globe_summary.dtypes){const id='storage:'+type;if(!rows.some(n=>n.id===id))rows.push({id,kind:'storage',xyz:[0,140,0],label:type+' · '+count+' tensors',color:'amber'});route(scene.id,id,'containment');}
  }
  const scope=scoredScope(),maximum=Math.max(0,...scope.rows.map(row=>Number.isFinite(row[scope.field])?row[scope.field]:0));for(const link of links)link.displayScore=displayedStrength(link.score,scene.scale,maximum);
  const idle=!scene.id&&!scene.relation;orbit.set(rows,links,scene.view,idle);story.hidden=!idle;if(idle&&facing)showFacing(facing);
  key.replaceChildren();for(const n of rows.filter(n=>n.selected||n.related||n.hub)){const b=button(n.label,()=>activate(n));b.dataset.color=n.color;key.append(b);}
  if(hoverDetail)caption.textContent=`Preview: ${nodes.get(scene.id).label} · ${peers.length} connections meet ${strength()}%. Click the model for details.`;else caption.textContent=chosen?'Connections through this pattern count shared occurrences, not whole-model similarity.':`${atlas.nodes.length} models remain on the holder. ${matches.size} match the filter. Hover a model to preview connections; click for details and related evidence.`;renderThreshold();
 }
 function heading(){const n=nodes.get(current.id),task=detail?.task_evidence?.[0];panel.replaceChildren(el('p',`${n.format.toUpperCase()} · ${n.tensors.toLocaleString()} tensors`,'atlas-kicker'),el('h3',n.label),el('p',task?`${task.declared_task||task.task} · ${task.basis==='declared'?'declared task':'inferred from recorded input/output shapes'}`:n.task?`${n.task} · declared task`:n.architecture.join(' / ')||'Task not recorded','note'));panel.querySelector('h3').tabIndex=-1;if(task?.basis==='inferred'){const why=el('details');why.append(el('summary','Why this task is inferred'),el('p',task.reason));panel.append(why);}}
 function peerButton(p,kind='structure'){const highlight=id=>{hoveredPeer=id;draw();orbit.highlight(id);};const b=button(null,()=>select(p.id),'atlas-related');b.dataset.peerId=p.id;if(Number.isFinite(p.score??p.coverage)&&(p.score??p.coverage)<strength())b.title='Below the line threshold. Select to inspect this candidate.';b.onpointerenter=b.onfocus=()=>highlight(p.id);b.onpointerleave=b.onblur=()=>highlight(null);if(Number.isFinite(p.score??p.coverage))b.dataset.score=p.score??p.coverage;b.dataset.color=color(p.id);b.style.setProperty('--strength',String((p.score??p.coverage??0)/100));b.append(el('span',short(nodes.get(p.id)?.label||p.label)),el('strong',kind==='shared'?pct(p.coverage)+' · '+(p.occurrences!=null?quantity(p.occurrences,'occurrences'):p.matched+'/'+p.total+' records'):p.valueLabel||p.status||((p.count!=null)?quantity(p.count,'records'):pct(p.score))));return b;}
 function pagination(count,size){if(count<=size)return;const nav=el('div',null,'atlas-actions'),prev=button('Previous groups',()=>visit({...current,page:current.page-1,part:null})),next=button('Next groups',()=>visit({...current,page:current.page+1,part:null}));prev.disabled=current.page===0;next.disabled=(current.page+1)*size>=count;nav.append(prev,el('span',`${current.page+1} / ${Math.ceil(count/size)}`),next);panel.append(nav);}
 function renderPanel(){
  if(current.relation){renderRelation();return;}
  if(!current.id){const all=matching();panel.replaceChildren(el('p','VISUAL SEARCH','atlas-kicker'),el('h3',`${all.length} ${all.length===1?'model':'models'} to explore`),el('p','Choose a model, then a feature to find related models. Back retraces your steps.','note'));const list=el('div',null,'atlas-example-list');for(const n of all.slice(current.page*MODELS,(current.page+1)*MODELS))list.append(button(n.label,()=>select(n.id)));panel.append(list);pagination(all.length,MODELS);const records=current.term&&!current.group?searchRecords?.(current.term).filter(n=>!nodes.has(n.id))||[]:[];if(records.length){panel.append(el('h4','Inspection records'),el('p','Matching library records without a structural search profile.','note'));for(const n of records){const link=onEvidence?button(n.title,()=>onEvidence(n.id)):el('a',n.title);if(!onEvidence)link.href=n.href;panel.append(link);}}else if(!all.length)panel.append(el('p','Try another name or choose All groups.'));return;}
  heading();if(error){panel.append(el('p','Model evidence could not load.'),button('Retry model',()=>apply({...current})));return;}if(!detail){panel.append(el('p','Loading model evidence…'));return;}
  if(current.view==='storage'){renderStorage();return;}if(current.part){renderPart();return;}if(current.view==='inside'){renderParts();return;}if(current.view==='lineage'){renderLineage();return;}
  panel.append(el('h4','Model relationships'),el('p','Follow a colored evidence connection.','note'));
  relationButtons();
  panel.append(el('h4','Closest recorded structures'),el('p','Select a model to explore; Compare opens its detailed evidence.','note'));
  appendPeers(relationPeers(),n=>{const row=el('div',null,'atlas-peer-row'),compare=button('Compare',()=>navigate(()=>onCompare(current.id,n.id)));compare.setAttribute('aria-label','Compare with '+nodes.get(n.id).label);row.append(peerButton(n),compare);const why=el('details',null,'atlas-shared-features');why.append(el('summary','Shared evidence'));why.ontoggle=()=>{if(why.open&&why.childElementCount===1){featureCards([current.id,n.id],why);if(why.childElementCount===1)why.append(el('p','No additional shared features recorded.','note'));}};row.append(why);return row;},panel,6);
  if(!detail.neighbors.length)panel.append(el('p','No catalog overlap under this metric.','note'));else if(detail.neighbors[0].score<20)panel.append(el('p','Only weak structural overlaps are recorded. These candidates do not establish a close catalog match.','note'));
  panel.append(el('p',`${detail.neighbors.length} candidates available. The threshold filters lines, not this list.`,'note'));
  panel.append(el('p',(detail.basis==='skeleton'?'Compute-skeleton':'Tensor name/shape')+' overlap supports retrieval, not ancestry or weight equality.','note'));
  featureCards([current.id]);
  if(declarations().length){panel.append(el('h4','Publisher-declared lineage'),el('p',declarations().map(d=>d.child===current.id?d.parent_repository+' → this model':'This model → '+nodes.get(d.child).label).join(' · '),'note'),button('Explore lineage connections',()=>visit({...current,view:'lineage'})));}
  const stats=el('div',null,'atlas-facts'),summary=detail.globe_summary;
  for(const [value,label]of [[detail.components.kind==='graph'?detail.components.count:detail.components.groups.length,detail.components.kind==='graph'?'serialized operators':'named groups'],[summary?.tensor_count,'stored tensor records']]){const row=el('div');row.append(el('strong',Number(value||0).toLocaleString()),el('span',label));stats.append(row);}panel.append(stats);
  const actions=el('div',null,'atlas-actions');actions.append(button('Explore internal structure',()=>visit({...current,view:'inside'})),button('Compare in Search',()=>navigate(()=>onQuery(current.id))));panel.append(actions);
  if(onEvidence)panel.append(button('Inspection & BOM',()=>onEvidence(current.id)));
  const page=el('a','Open model evidence ↗');page.href=modelPage(current.id)||modelPagePath(nodes.get(current.id).repository||nodes.get(current.id).label);panel.append(page);
 }
 function relationButtons(){const actions=el('div',null,'atlas-relation-buttons');for(const [type,label,color]of RELATIONS){const b=button(label,()=>visit({...current,view:'models',part:null,storage:null,relation:'relation:'+type}));b.dataset.color=color;actions.append(b);}panel.append(actions);}
 function renderRelation(){const r=evidence.get(current.relation),peers=relationPeers();panel.replaceChildren(el('p','RELATION EVIDENCE','atlas-kicker'),el('h3',r.label),el('p',quantity(r.members.length,'indexed models')+' with this evidence.','note'));if(current.id){panel.append(el('p','Selected model: '+nodes.get(current.id).label,'note'));if(!r.members.some(m=>m.id===current.id))panel.append(el('p','Absent from the selected scope. Showing catalog connections.','note'));}
  panel.append(el('p',r.type==='declared'?'Model-card declarations, not proof of historical derivation.':r.type==='arithmetic'?'Receipts retain procedure and status. Reproduction alone does not mean acceptance.':r.type==='storage'?'Shared storage type does not establish equal architecture or weights.':r.type==='tensor'?'Name/shape correspondence; stored values are not compared.':'Structural retrieval, not evidence of ancestry.','note'));
  if(r.basis){panel.append(el('p',r.basis+' · '+r.description,'note'));const m=r.members.find(m=>m.id===current.id);if(m){panel.append(el('h4',quantity(m.count,r.unit)+' in the selected scope'));const facts=el('div',null,'atlas-feature-evidence');for(const e of m.examples)facts.append(el('code',e.location),el('p',e.detail));panel.append(facts,el('p','Showing '+m.examples.length+' of '+m.count+' recorded locations.','note'));}}
  if(r.hub){const list=el('div',null,'atlas-component-list');appendPeers(atlas.topology.nodes.filter(n=>!n.hub&&n.type===r.type),n=>button(n.label+' · '+n.members.length+' models',()=>visit({...current,relation:n.id})),list);panel.append(list);}
  panel.append(el('h4',current.id?'Connected models':'Models with this evidence'));appendPeers(peers);if(!peers.length)panel.append(el('p',r.hub?'No corresponding recorded relationship for this selection.':'No other indexed model records this feature.','note'));
  const co=strongRelations(atlas.topology.edges.filter(e=>e.from===r.id||e.to===r.id),scoredScope().cooccurrence?strength():75).sort((a,b)=>b.score-a.score);if(co.length){panel.append(el('h4','Evidence occurring in the same models'));appendPeers(co,e=>{const id=e.from===r.id?e.to:e.from;return button(evidence.get(id).label+' · '+pct(e.score)+' · '+quantity(e.shared,'shared models'),()=>visit({...current,relation:id}));});}
 }
 function featureCards(ids,container=panel){
  const features=atlas.topology.nodes.filter(n=>n.basis&&ids.every(id=>n.members.some(m=>m.id===id))).sort((a,b)=>a.members.length-b.members.length||a.label.localeCompare(b.label));
  if(!features.length)return;
  const section=el('section',null,'atlas-feature-cards');section.append(el('h4',ids.length>1?'Recorded features in both scopes':'Architecture evidence'),el('p','Explore recorded locations and connected models. Features do not alter retrieval scores.','note'));
  const card=n=>{const b=button(null,()=>visit({...current,view:'models',part:null,storage:null,relation:n.id}),'atlas-feature-card');b.dataset.featureId=n.id;b.dataset.color=n.color;const m=n.members.find(m=>m.id===ids[0]);b.append(el('strong',n.label),el('small',n.basis+' · '+quantity(m.count,n.unit)),el('span',n.members.length+' / '+atlas.nodes.length+' models'));b.style.setProperty('--prevalence',100*n.members.length/atlas.nodes.length+'%');return b;};
  features.slice(0,4).forEach(n=>section.append(card(n)));if(features.length>4){const more=el('details');more.append(el('summary','Explore '+(features.length-4)+' more features'));features.slice(4).forEach(n=>more.append(card(n)));section.append(more);}container.append(section);
 }
 function renderParts(){const p=detail.components;featureCards([current.id]);panel.append(button('Stored tensor inventory',()=>visit({...current,view:'storage',part:null,relation:null})));panel.append(el('h4',p.label),el('p',p.kind==='graph'?'Explore recorded kernels, strides and patterns shared with other models.':'Explore stored tensor groups and matching names and shapes in other models.','note'));const list=el('div',null,'atlas-component-list');
  for(const g of p.groups.slice(current.page*PAGE,(current.page+1)*PAGE)){const b=button(null,()=>visit({...current,part:g.id}),'atlas-component');b.dataset.componentId=g.id;b.append(el('strong',g.label),el('small',g.descriptor||g.context||'', 'atlas-descriptor'),el('span',quantity(g.count,g.unit)));list.append(b);}panel.append(list);pagination(p.groups.length,PAGE);panel.append(el('p',p.boundary,'note'));
 }
 function renderPart(){const g=part();if(!g)return;panel.append(el('h4',g.label),el('p',quantity(g.count,g.unit),'atlas-storage-total'),el('p',g.descriptor||detail.components.boundary,'note'));if(g.context)panel.append(el('p',g.context,'note'));
  const evidence=el('details');evidence.append(el('summary','Recorded locations and attributes'));if(g.locations)evidence.append(el('p',g.locations.map(id=>'#'+id).join(', ')));for(const example of g.examples){evidence.append(el('p',example.name?`${example.name} · [${example.shape.join(' × ')}] · ${example.dtype}`:`#${example.id} ${example.op}`));for(const p of example.properties||[])evidence.append(el('small',p.field+': '+p.value));}panel.append(evidence,el('h4','Models sharing this structure'));const peers=el('div',null,'atlas-shared');appendPeers(shared,p=>peerButton(p,'shared'),peers);peers.append(el('p',`${shared.length} candidates available; the threshold filters their lines. ${detail.components.kind==='graph'?'Counts describe overlapping patterns, not independent blocks.':'Name/shape correspondence does not establish equal weights.'}`,'note'));panel.append(peers);
 }
 function renderStorage(){const s=detail.globe_summary;panel.append(el('h4',s.basis==='serialized_constants'?'Serialized constants':'Stored tensor records'),el('p',s.tensor_count.toLocaleString()+' records','atlas-storage-total'));if(s.selected_file_count>1)panel.append(el('p',`Combined inventory across ${s.selected_file_count} selected files; may include variants.`,'note'));for(const [type,count]of s.dtypes){const row=button(null,()=>visit({...current,storage:'storage:'+type}),'atlas-storage-row');row.setAttribute('aria-pressed',String(current.storage==='storage:'+type));row.append(el('strong',type),el('span',count.toLocaleString()));panel.append(row);}panel.append(el('p',s.logical_bytes===null?'Payload size is not fully known.':BigInt(s.logical_bytes).toLocaleString()+' logical payload bytes.','note'),el('p',s.boundary,'note'));}
 function renderLineage(){panel.append(el('h4','Publisher-declared lineage'),el('p','Follow dashed model-card declarations to a base or derivative.','note'));
  for(const [label,rows,parent]of [['Declared bases',atlas.declarations.filter(d=>d.child===current.id),true],['Declared derivatives',atlas.declarations.filter(d=>d.parents.includes(current.id)),false]]){const section=el('section',null,'atlas-lineage-group');section.append(el('h4',label));if(!rows.length)section.append(el('p','No declaration recorded.','note'));for(const d of rows){const ids=parent?d.parents:[d.child];for(const id of ids)section.append(button(nodes.get(id).label,()=>visit({...fresh(),id,view:'lineage'}),'atlas-related'));if(!ids.length)section.append(el('p',d.parent_repository+' · repository not indexed'));section.append(el('small','Publisher relation: '+d.relation+(parent?' · exact parent file/revision unspecified':'')));if(/^https:\/\//.test(d.source||'')){const a=el('a','Declaration source ↗');a.href=d.source;section.append(a);}}panel.append(section);}panel.append(el('p','Historical derivation is not verified.','note'));
 }
 async function navigate(action){checkpoint();const controls=[...panel.querySelectorAll('button')].map(b=>[b,b.disabled]);controls.forEach(([b])=>b.disabled=true);try{await action();}catch(e){live.textContent=e.message;}finally{controls.forEach(([b,disabled])=>{if(b.isConnected)b.disabled=disabled;});}}
 let lastWidth=0,resizeFrame=0;const resize=new ResizeObserver(entries=>{const width=entries[0].contentRect.width;if(!disposed&&width>0&&Math.abs(width-lastWidth)>1){lastWidth=width;cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{if(!disposed)draw();});}});resize.observe(chart);
 function filter(value){orbit.pause();if(!current.id&&current.term===value.trim())return;if(search.value!==value)search.value=value;void apply({...fresh(),term:value.trim()},false,true);}
 search.oninput=()=>{filter(search.value);live.textContent=matching().length+' models match; all '+atlas.nodes.length+' remain visible.';onSearch(search.value);};
 thresholdInfo.setAttribute('role','status');
 root.onkeydown=e=>{if(e.key==='Escape'&&!['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)){e.preventDefault();if(cursor>0)travel(-1);else if(current.id)void visit({...fresh(),id:current.id});}};
 render();orbit.tour(network.topics);
 return {select,restore,filter,selected:()=>current.id,destroy(){disposed=true;serial++;hoverSerial++;cancelAnimationFrame(thresholdFrame);resize.disconnect();cancelAnimationFrame(resizeFrame);orbit.destroy();root.onkeydown=null;root.replaceChildren();}};
}
