import {ribbonPath,ribbonPoint} from './model-atlas-relationships.js';
// One retained scene. Coordinates organize evidence; they are not learned embeddings.
const svg=(tag,attrs={},text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))attribute(n,k,v);if(text!=null)n.textContent=text;return n;};
const turn=Math.PI*2;
const data=(n,k,v)=>{if(n.dataset[k]!==v)n.dataset[k]=v;};
const attribute=(n,k,v)=>{v=String(v);if(n.getAttribute(k)!==v)n.setAttribute(k,v);};
const style=(n,k,v)=>{if(n.style.getPropertyValue(k)!==v)n.style.setProperty(k,v);};
let instance=0;
export function modelOrbit(root,{activate,onHover=()=>{},onMotion=()=>{},onTopic=()=>{},onBrowse=()=>{},onDrop=()=>{},onRest=()=>{}}){
 const reduce=matchMedia('(prefers-reduced-motion:reduce)'),compact=matchMedia('(max-width:600px)'),uid='globe-'+ ++instance;
 const nodes=new Map(),edges=new Map(),batches=new Map(),grid=[],particles=[];
 const measure=document.createElement("canvas").getContext("2d"),labelCache=new Map();
 function labelMetrics(value,size,family,max=Infinity){
  const key=JSON.stringify([value,size,family,max]);if(labelCache.has(key))return labelCache.get(key);
  measure.font=`${size}px ${family}`;let text=value;
  if(measure.measureText(text).width>max){let low=0,high=text.length;while(low<high){const mid=Math.ceil((low+high)/2);if(measure.measureText(value.slice(0,mid)+"…").width<=max)low=mid;else high=mid-1;}text=value.slice(0,low)+"…";}
  const result={text,width:measure.measureText(text).width};if(labelCache.size>2048)labelCache.clear();labelCache.set(key,result);return result;
 }
 let topics=[],phase=0,presenting=true,allowTour=true,ring=0,viewpoint='globe',front='',wheelTimer=0;
 let yaw=0,pitch=.32,frame=0,last=0,drag=null,moved=false,disposed=false,visible=false,motionState='',wantsMotion=false,tween=null,order=[],hover=null;
 const state=()=>tween?'settling':wantsMotion&&!reduce.matches&&visible&&!document.hidden&&!drag&&!root.matches(':hover')&&!root.contains(document.activeElement)?'running':'paused';
 const project=([x,y,z])=>{const a=x*Math.cos(yaw)+z*Math.sin(yaw),b=z*Math.cos(yaw)-x*Math.sin(yaw);return {x:350+a,y:345+y*Math.cos(pitch)-b*Math.sin(pitch),z:y*Math.sin(pitch)+b*Math.cos(pitch)};};
 const defs=svg('defs'),gradient=svg('radialGradient',{id:uid,cx:'35%',cy:'25%',r:'75%'});
 for(const [offset,color]of [[0,'--globe-light'],[.65,'--globe-body'],[1,'--globe-edge']])gradient.append(svg('stop',{offset,'stop-color':`var(${color})`}));defs.append(gradient);
 const base=svg('g',{'aria-hidden':'true',class:'atlas-globe-base'});
 base.append(svg('ellipse',{cx:350,cy:629,rx:180,ry:14,class:'atlas-globe-shadow'}),svg('path',{d:'M350 603 L350 627 M297 628 L403 628',class:'atlas-globe-stand'}),svg('ellipse',{cx:350,cy:345,rx:275,ry:258,transform:'rotate(-14 350 345)',class:'atlas-globe-holder'}),svg('ellipse',{cx:350,cy:345,rx:287,ry:270,transform:'rotate(-14 350 345)',class:'atlas-globe-rim'}),svg('circle',{cx:350,cy:345,r:215,fill:`url(#${uid})`,class:'atlas-globe-shell'}),svg('path',{d:'M192 272 A182 182 0 0 1 403 172',class:'atlas-globe-glint'}));
 const ringMarker=svg('path',{d:'M636 345h12',class:'atlas-ring-marker','aria-hidden':'true'});base.append(ringMarker,svg('text',{x:350,y:594,'text-anchor':'middle',class:'atlas-drop-inside'},'Release to inspect model parts'),svg('text',{x:350,y:594,'text-anchor':'middle',class:'atlas-drop-related'},'Release to find related models'));
 const background=svg('g',{'aria-hidden':'true'}),mesh=svg('g',{'aria-hidden':'true',class:'atlas-globe-mesh'}),linkLayer=svg('g',{'aria-hidden':'true'}),nodeLayer=svg('g');
 const sparks=svg('g',{'aria-hidden':'true',class:'atlas-sparks'});root.replaceChildren(defs,base,mesh,background,linkLayer,sparks,nodeLayer);
 for(let i=0;i<6;i++){const n=svg('circle',{r:2.6,class:'atlas-spark'});sparks.append(n);particles.push(n);}
 for(let k=0;k<10;k++){
  const points=Array.from({length:73},(_,i)=>{const a=i*turn/72;if(k<6){const b=k*Math.PI/6;return [215*Math.cos(a)*Math.cos(b),215*Math.sin(a),215*Math.cos(a)*Math.sin(b)];}const y=(k-7.5)*75,r=Math.sqrt(215**2-y*y);return [r*Math.cos(a),y,r*Math.sin(a)];});
  const node=svg('path');grid.push({points,node});mesh.append(node);
 }
 function stopTween(){if(tween){const done=tween.done;tween=null;done();}}
 function schedule(){cancelAnimationFrame(frame);if(disposed)return;const current=state();data(root,'motion',current);if(current!=='running'&&!tween)last=0;data(root,'tour',presenting&&allowTour&&current==='running'?'playing':'paused');const next=wantsMotion&&!reduce.matches,key=String(next)+reduce.matches;if(key!==motionState){motionState=key;onMotion(next);}if(visible&&!document.hidden&&(tween||current==='running'))frame=requestAnimationFrame(tick);}
 function tick(now){if(disposed)return;if(now-last<32){frame=requestAnimationFrame(tick);return;}const elapsedMs=now-(last||now),dt=Math.min(60,elapsedMs);last=now;
  if(tween){const t=reduce.matches?1:Math.min(1,(now-tween.start)/650),e=1-(1-t)**3;yaw=tween.yaw+tween.delta*e;ring=tween.ring+tween.ringDelta*e;pitch=tween.pitch+(tween.targetPitch-tween.pitch)*e;if(t===1)stopTween();}
  else if(state()==='running'){yaw+=dt*.000035;phase=(phase+dt/7000)%1;}
  paint();schedule();
 }
 let externalHover=null;
 function setHover(id){if(hover===id)return;hover=id;onHover(nodes.get(id)?.kind==='model'?id:null);paint();}
 function paint(){
  let focus=externalHover||hover;
  data(root,'ring',ring.toFixed(5));data(root,'viewpoint',viewpoint);
  data(root,'yaw',yaw.toFixed(5));data(root,'motion',state());
  for(const r of grid)attribute(r.node,'d',r.points.map((p,i)=>{const v=project(p);return `${i?'L':'M'}${v.x.toFixed(1)},${v.y.toFixed(1)}`;}).join(' '));
  const map=new Map(),linked=new Set();if(focus)for(const e of edges.values())if(!e.exit&&[e.from,...(e.via||[]),e.to].includes(focus))for(const id of [e.from,...(e.via||[]),e.to])linked.add(id);
  const interior=[...nodes.values()].filter(n=>n.kind!=='model');
  for(const n of interior)map.set(n.id,project(n.xyz));
  // Keep projected dots distinct; picking and ribbons use these same positions.
  for(let pass=0;pass<8;pass++)for(let i=0;i<interior.length;i++)for(let j=i+1;j<interior.length;j++){
   const a=interior[i],b=interior[j],p=map.get(a.id),q=map.get(b.id);let dx=p.x-q.x,dy=p.y-q.y,d=Math.hypot(dx,dy);const gap=(a.hub?14:7)+(b.hub?14:7);
   if(d>=gap||a.selected&&b.selected)continue;if(!d){dx=1;d=1;}const shift=(gap-d)*.55;
   if(!a.selected){p.x+=dx/d*shift;p.y+=dy/d*shift;}if(!b.selected){q.x-=dx/d*shift;q.y-=dy/d*shift;}
  }
  for(const n of nodes.values()){
   const p=n.kind==='model'?holder(n):map.get(n.id);map.set(n.id,p);n.screen=p;attribute(n.element,'transform',`translate(${p.x.toFixed(2)} ${p.y.toFixed(2)})`);
   data(n.element,'dim',String(Boolean(focus&&n.id!==focus&&!linked.has(n.id))));data(n.element,'depth',p.z.toFixed(2));
   if(n.kind!=='model')style(n.element,'--depth',(.38+.62*(p.z+215)/430).toFixed(3));
  }
  const facing=interior.filter(n=>n.kind==='evidence'&&!n.hub).sort((a,b)=>map.get(b.id).z-map.get(a.id).z).slice(0,3);
  const ringModel=[...nodes.values()].filter(n=>n.kind==='model').sort((a,b)=>Math.abs(Math.atan2(Math.sin(a.angle+ring),Math.cos(a.angle+ring)))-Math.abs(Math.atan2(Math.sin(b.angle+ring),Math.cos(b.angle+ring))))[0];
  const candidate=allowTour?(viewpoint==='ring'?ringModel:facing[0]):null;
  if(candidate){const topic=topics.find(t=>t.id===candidate.id);if(front!==candidate.id){front=candidate.id;root.dataset.front=front;onTopic(candidate.kind==='model'?candidate:topic||candidate);}}
  else{front='';delete root.dataset.front;}
  for(const n of nodes.values())data(n.element,'front',String(n.id===front));
  const occupied=[];
  for(const n of [...nodes.values()].filter(n=>n.kind!=='model').sort((a,b)=>(b.selected-a.selected)||(map.get(b.id).z-map.get(a.id).z))){
   const p=map.get(n.id);let shown=false;if(n.kind==='evidence'&&!n.hub&&!n.selected&&focus!==n.id&&!(allowTour&&facing.includes(n))){style(n.labelElement,'visibility','hidden');continue;}
   if(p.z>=0||n.selected||focus===n.id||allowTour&&n.id===front)for(const dy of [-21,32,-45,56]){const box={x:p.x-n.labelWidth/2,y:p.y+dy-n.labelHeight,w:n.labelWidth,h:n.labelHeight};if(occupied.some(b=>box.x<b.x+b.w+8&&box.x+box.w+8>b.x&&box.y<b.y+b.h+5&&box.y+box.h+5>b.y))continue;attribute(n.text,'y',dy);occupied.push(box);shown=true;break;}
   style(n.labelElement,'visibility',shown?'visible':'hidden');
  }
  const active=[],litNodes=new Set();data(root,'tour',presenting&&allowTour&&state()==='running'?'playing':'paused');data(root,'topic',front);
  const paths=new Map();
  for(const e of edges.values()){
   if(e.exit)continue;
   const ids=[e.from,...(e.via||[]),e.to],path=ids.map(id=>map.get(id));if(!path.every(Boolean))continue;const d=ribbonPath(path);e.points=path;
   const lit=allowTour?Boolean(front&&(ids.includes(front)||e.topic===front)):!e.context&&e.kind!=='cooccurrence';
   const dim=Boolean(focus&&!ids.includes(focus)),group=(e.context||e.kind==='cooccurrence')&&!lit,key=[e.kind,e.color,e.displayScore,dim].join('|');
   if(group){if(!batches.has(key)){const p=e.node.cloneNode(false);p.classList.remove('atlas-edge');p.style.display='';p.dataset.active='false';p.dataset.dim=String(dim);batches.set(key,p);background.append(p);}paths.set(key,(paths.get(key)||'')+d);}else attribute(e.node,'d',d);
   const display=group?'none':'';if(e.node.style.display!==display)e.node.style.display=display;
   if(lit)for(const id of ids)litNodes.add(id);data(e.node,'active',String(lit));data(e.node,'dim',String(dim));if(lit&&active.length<particles.length)active.push(e);
  }
  for(const [key,d]of paths)attribute(batches.get(key),'d',d);
  for(const [key,p]of batches)if(!paths.has(key)){p.remove();batches.delete(key);}
  for(const n of nodes.values())data(n.element,'ambient',String(allowTour&&litNodes.has(n.id)));
  particles.forEach((n,i)=>{const e=active[i];style(n,'display',e&&!reduce.matches?'':'none');if(!e||reduce.matches)return;const p=ribbonPoint(e.points,(phase+i/particles.length)%1);attribute(n,'cx',p.x);attribute(n,'cy',p.y);data(n,'color',e.color||'teal');});
 }
 function holder(n){
  const a=n.angle+ring,right=Math.cos(a)>=0;
  if(n.ring!==ring){n.ring=ring;attribute(n.labelElement,'transform',`rotate(${a*180/Math.PI+(right?0:180)})`);attribute(n.text,'text-anchor',right?'start':'end');attribute(n.text,'x',right?13:-13);attribute(n.labelHit,'x',right?10:-165);}
  return {x:350+Math.cos(a)*275,y:345+Math.sin(a)*258,z:0};
 }
 function pause(){intro?.cancel();presenting=false;wantsMotion=false;stopTween();paint();schedule();}
 function settle(delta,targetPitch=pitch,ringDelta=0){wantsMotion=false;stopTween();return new Promise(done=>{tween={yaw,pitch,ring,ringDelta,delta,targetPitch,start:performance.now(),done};if(!visible||document.hidden||reduce.matches){yaw+=delta;ring+=ringDelta;pitch=targetPitch;stopTween();paint();}schedule();});}
 function focus(id){const n=nodes.get(id);if(!n||n.kind==='model')return Promise.resolve();const target=Math.atan2(n.xyz[2],n.xyz[0])-Math.PI/2;return settle(Math.atan2(Math.sin(target-yaw),Math.cos(target-yaw)),.22);}
 function nodeFor(row){
  let n=nodes.get(row.id);if(n)return n;
  const element=svg('g',{class:'atlas-node atlas-orbit-node',role:'button',tabindex:'-1','data-orbit-id':row.id}),hit=svg('circle',{class:'atlas-hit'}),dot=svg('circle',{class:'atlas-dot'}),title=svg('title'),label=svg('g',{class:'atlas-label'}),text=svg('text'),labelHit=svg('rect',{fill:'transparent'}),leader=svg('path',{class:'atlas-label-link'});
  label.append(labelHit,text);element.append(hit,dot,leader,label,title);nodeLayer.append(element);n={element,hit,dot,title,labelElement:label,text,labelHit,leader};nodes.set(row.id,n);
  element.onclick=event=>{if(n.kind==='model'&&(!moved||event.detail===0)){pause();activate(event.detail===0?n:nearest(event,true)||n);}};
  element.onpointerenter=e=>{if(e.pointerType!=='touch')setHover(n.id);};element.onpointerleave=()=>setHover(null);
  element.onfocus=()=>setHover(n.id);element.onblur=()=>setHover(null);
  element.onkeydown=event=>{const i=order.indexOf(n.id);if(event.key==='Enter'||event.key===' '){event.preventDefault();moved=false;pause();activate(n);return;}const j=event.key==='ArrowRight'||event.key==='ArrowDown'?(i+1)%order.length:event.key==='ArrowLeft'||event.key==='ArrowUp'?(i+order.length-1)%order.length:event.key==='Home'?0:event.key==='End'?order.length-1:null;if(j!==null){event.preventDefault();for(const other of nodes.values())other.element.tabIndex=-1;const next=nodes.get(order[j]);next.element.tabIndex=0;next.element.focus();}};
  return n;
 }
 function build(combined,links,nextMode,tourAllowed=true){
  const width=Math.max(1,root.getBoundingClientRect().width),family=getComputedStyle(root).fontFamily;
  allowTour=tourAllowed;
  const ids=new Set(combined.map(n=>n.id)),focused=root.contains(document.activeElement),active=focused?document.activeElement.dataset.orbitId:root.querySelector('[tabindex="0"]')?.dataset.orbitId,tabstop=ids.has(active)?active:combined[0]?.id;
  for(const [id,n]of nodes)if(!ids.has(id)){n.element.remove();nodes.delete(id);}
  if(hover&&!ids.has(hover))hover=null;
  root.dataset.lens=nextMode;order=combined.map(n=>n.id);attribute(root,'viewBox',compact.matches?'15 10 670 670':'-135 -140 970 970');
  const unit=(compact.matches?670:970)/width;root.style.setProperty('--globe-text-size',12*unit+'px');
  for(const row of combined){
   const n=nodeFor(row);Object.assign(n,row);const layoutKey=JSON.stringify([unit,row.kind,row.label,row.shortLabel,row.angle,row.color,row.selected,row.related,row.muted,row.hub,row.strength,ring]);if(n.layoutKey===layoutKey)continue;n.layoutKey=layoutKey;const model=n.kind==='model',a=(row.angle??0)+ring;n.ring=ring;
   n.xyz=row.xyz||[0,0,0];
   n.element.dataset.layer=model?'holder':n.kind==='storage'?'storage':n.kind==='evidence'?'evidence':'architecture';n.element.dataset.hub=String(Boolean(n.hub));n.element.dataset.muted=String(Boolean(n.muted));n.element.dataset.related=String(Boolean(n.related));n.element.dataset.color=n.color||'teal';n.element.dataset.selected=String(Boolean(n.selected));attribute(n.element,'aria-label',n.label);attribute(n.element,'aria-pressed',String(Boolean(n.selected)));
   n.title.textContent=row.label;attribute(n.hit,'r',model?8:Math.max(12,22*unit));attribute(n.dot,'r',model?(n.selected?7:n.related?4.8:3.2):n.kind==='evidence'?(n.hub?10:3+3*(n.strength||.2)):8);
   if(model)n.element.dataset.modelId=n.id;else if(n.kind==='component')n.element.dataset.componentId=n.id;
   attribute(n.text,'class',model?'atlas-node-label':'atlas-core-label');attribute(n.text,'text-anchor','middle');attribute(n.text,'x',0);attribute(n.text,'y',-21);n.text.textContent=row.shortLabel||row.label;attribute(n.leader,'d','');n.labelElement.removeAttribute('transform');
   n.labelHeight=18*unit;n.labelWidth=labelMetrics(n.text.textContent,12*unit,family).width;attribute(n.labelHit,'width',0);attribute(n.labelHit,'height',0);
   if(model){const right=Math.cos(a)>=0,flip=right?0:180;attribute(n.labelElement,'transform',`rotate(${a*180/Math.PI+flip})`);attribute(n.text,'text-anchor',right?'start':'end');attribute(n.text,'x',right?13:-13);attribute(n.text,'y',4);n.text.style.fontSize=10*unit+'px';n.text.textContent=labelMetrics(n.text.textContent,10*unit,family,150).text;attribute(n.labelHit,'x',right?10:-165);attribute(n.labelHit,'y',-8*unit);attribute(n.labelHit,'width',155);attribute(n.labelHit,'height',15*unit);style(n.labelElement,'visibility',compact.matches?'hidden':'visible');}
  }
  for(const n of nodes.values())attribute(n.element,'tabindex',n.id===tabstop?0:-1);
  if(focused&&!ids.has(active))nodes.get(tabstop)?.element.focus({preventScroll:true});
  const edgeIds=new Set();for(const l of links){if(!ids.has(l.from)||!ids.has(l.to))continue;const key=(l.context?'context:':'')+l.kind+'|'+l.from+'|'+l.to+'|'+(l.via||[]).join('|');edgeIds.add(key);let e=edges.get(key);if(!e){e={node:svg('path',{class:'atlas-edge atlas-ribbon'})};edges.set(key,e);linkLayer.append(e.node);e.fresh=true;}if(e.exit){e.exit.cancel();e.exit=null;e.node.classList.add('atlas-edge');}Object.assign(e,l);e.node.dataset.from=l.from;e.node.dataset.to=l.to;e.node.dataset.kind=l.kind;e.node.dataset.context=String(Boolean(l.context));e.node.dataset.topic=l.topic||'';e.node.dataset.via=(l.via||[]).join('|');e.node.dataset.color=l.color||nodes.get(l.to).color||'slate';attribute(e.node,'stroke-width',.6+3*(l.displayScore??l.score??50)/100);if(Number.isFinite(l.score))e.node.dataset.score=l.score;else delete e.node.dataset.score;e.node.style.setProperty('--strength',(l.displayScore??l.score??50)/100);}
  for(const [key,e]of edges)if(!edgeIds.has(key)&&!e.exit){if(reduce.matches||e.node.style.display==='none'){e.node.remove();edges.delete(key);}else{e.node.classList.remove('atlas-edge');e.exit=e.node.animate({opacity:0},{duration:180,fill:'forwards'});e.exit.onfinish=()=>{e.node.remove();edges.delete(key);};}}paint();
  for(const e of edges.values())if(e.fresh){e.fresh=false;if(!reduce.matches&&e.node.style.display!=='none')e.node.animate([{opacity:0},{}],{duration:220,easing:'ease-out'});}schedule();
 }
 function touchInput(e){return e.pointerType==='touch'||(compact.matches&&matchMedia('(pointer:coarse)').matches);}
 function nearest(e,models=false){const matrix=root.getScreenCTM();if(!matrix)return null;const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse()),touchRadius=touchInput(e)?22/Math.hypot(matrix.a,matrix.b):0;let best=null,distance=Infinity;for(const n of nodes.values())if(models||n.kind!=='model'){const v=n.screen||project(n.xyz),d=Math.hypot(p.x-v.x,p.y-v.y);if(d<distance&&d<=Math.max(touchRadius,Number(n.hit.getAttribute('r')))){best=n;distance=d;}}return best;}
 root.onclick=e=>{if(moved||e.target.closest('[data-layer=holder]'))return;const n=nearest(e,touchInput(e));if(n){pause();activate(n);}else{pause();browse('globe');paint();onRest();}};
 let intro=null,introduced=false;mesh.style.transformOrigin='350px 345px';
 const intersect=new IntersectionObserver(entries=>{visible=entries.at(-1).isIntersecting;if(!visible){stopTween();intro?.cancel();}else if(!introduced){introduced=true;if(!reduce.matches){const animations=[mesh.animate([{opacity:.1},{opacity:1}],{duration:900,easing:'ease-out'}),nodeLayer.animate([{opacity:0},{opacity:1}],{duration:1200,easing:'ease-out'}),linkLayer.animate([{opacity:0},{opacity:1}],{duration:1500,easing:'ease-out'})];intro={cancel:()=>animations.forEach(a=>a.cancel())};}}schedule();},{threshold:.1});intersect.observe(root);
 const visibility=()=>{if(document.hidden||reduce.matches){stopTween();intro?.cancel();}paint();schedule();};document.addEventListener('visibilitychange',visibility);reduce.addEventListener('change',visibility);
 const local=e=>new DOMPoint(e.clientX,e.clientY).matrixTransform(root.getScreenCTM().inverse());
 const radius=p=>Math.hypot((p.x-350)/275,(p.y-345)/258);
 const angle=p=>Math.atan2((p.y-345)/258,(p.x-350)/275);
 const rest=()=>{if(!disposed)onRest();};
 function browse(mode){hover=null;externalHover=null;onHover(null);onBrowse();viewpoint=mode;}
 function rotate(delta,mode='globe'){pause();browse(mode);return (mode==='ring'?settle(0,pitch,delta):settle(delta)).then(rest);}
 root.onpointerenter=root.onfocusin=schedule;root.onpointerleave=()=>{if(!drag)setHover(null);schedule();};root.onfocusout=()=>queueMicrotask(schedule);
 root.ondragstart=e=>e.preventDefault();
 root.onpointerdown=e=>{if(e.button!==0||drag)return;pause();moved=false;const p=local(e),node=(e.pointerType==='touch'?nearest(e,true):nodes.get(e.target.closest('[data-orbit-id]')?.dataset.orbitId))||nearest(e);drag={pointer:e.pointerId,x:e.clientX,y:e.clientY,yaw,pitch,ring,angle:angle(p),node,mode:node?.kind==='model'||radius(p)>.87?'ring':'globe'};};
 root.onpointermove=e=>{if(drag&&e.pointerId!==drag.pointer)return;if(!drag){if(!e.target.closest('[data-layer=holder]'))setHover(nearest(e)?.id||null);return;}const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)<7&&!moved)return;
  e.preventDefault();if(!moved){moved=true;root.setPointerCapture(e.pointerId);browse(drag.mode);}const p=local(e);root.dataset.drop=drag.node?.kind==='model'&&radius(p)<.72?'inside':drag.node&&drag.node.kind!=='model'&&radius(p)>1?'related':'';
  if(drag.mode==='ring'){const d=angle(p)-drag.angle;ring=drag.ring+Math.atan2(Math.sin(d),Math.cos(d));}else{yaw=drag.yaw+dx/150;pitch=Math.max(-1,Math.min(1,drag.pitch+dy/220));}paint();schedule();};
 const finish=(e,cancel=false)=>{if(!drag||e.pointerId!==drag.pointer)return;const d=drag,target=root.dataset.drop;drag=null;delete root.dataset.drop;if(root.hasPointerCapture(d.pointer))root.releasePointerCapture(d.pointer);if(moved){onRest();if(!cancel&&target)onDrop(d.node,target);}schedule();};
 root.onpointerup=e=>finish(e);root.onpointercancel=e=>finish(e,true);root.onlostpointercapture=e=>finish(e,true);
 const wheel=e=>{if(!e.shiftKey||e.ctrlKey)return;e.preventDefault();pause();const mode=radius(local(e))>.87?'ring':'globe';browse(mode);const delta=Math.max(-.3,Math.min(.3,(e.deltaY||e.deltaX)*(e.deltaMode===1?.025:.002)));if(mode==='ring')ring+=delta;else yaw+=delta;paint();schedule();clearTimeout(wheelTimer);wheelTimer=setTimeout(rest,160);};root.addEventListener('wheel',wheel,{passive:false});
 return {set:build,pause,highlight(id){if(externalHover===id)return;externalHover=id;paint();},tour(rows){topics=rows;front='';paint();},focus,pose:()=>({yaw,pitch,ring,viewpoint}),restore(p){if(!Number.isFinite(p?.yaw)||!Number.isFinite(p?.pitch))return;presenting=false;wantsMotion=false;stopTween();yaw=p.yaw;ring=Number.isFinite(p.ring)?p.ring:0;viewpoint=p.viewpoint==='ring'?'ring':'globe';pitch=Math.max(-1,Math.min(1,p.pitch));paint();schedule();},toggle(){wantsMotion=!wantsMotion;presenting=wantsMotion;stopTween();paint();schedule();},rotate,reset(){pause();browse('globe');return settle(-yaw,.32,-ring).then(rest);},destroy(){disposed=true;intro?.cancel();for(const e of edges.values())e.exit?.cancel();stopTween();cancelAnimationFrame(frame);intersect.disconnect();clearTimeout(wheelTimer);root.removeEventListener('wheel',wheel);document.removeEventListener('visibilitychange',visibility);reduce.removeEventListener('change',visibility);for(const name of ['onclick','ondragstart','onpointerdown','onpointermove','onpointerup','onpointercancel','onlostpointercapture','onpointerenter','onpointerleave','onfocusin','onfocusout'])root[name]=null;}};
}
