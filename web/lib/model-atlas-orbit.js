import {ribbonPath} from './model-atlas-relationships.js';
// One retained scene. Coordinates organize evidence; they are not learned embeddings.
const svg=(tag,attrs={},text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};
const turn=Math.PI*2;
const data=(n,k,v)=>{if(n.dataset[k]!==v)n.dataset[k]=v;};
let instance=0;
export function modelOrbit(root,{activate,onHover=()=>{},onMotion=()=>{},onTopic=()=>{}}){
 const reduce=matchMedia('(prefers-reduced-motion:reduce)'),compact=matchMedia('(max-width:600px)'),uid='globe-'+ ++instance;
 const nodes=new Map(),edges=new Map(),batches=new Map(),grid=[],particles=[];
 let topics=[],topicIndex=0,elapsed=0,phase=0,presenting=true,allowTour=true;
 let yaw=0,pitch=.32,frame=0,last=0,drag=null,moved=false,disposed=false,visible=false,motionState='',wantsMotion=true,tween=null,order=[],hover=null;
 const state=()=>tween?'settling':wantsMotion&&!reduce.matches&&visible&&!document.hidden&&!drag&&!root.matches(':hover')&&!root.contains(document.activeElement)?'running':'paused';
 const project=([x,y,z])=>{const a=x*Math.cos(yaw)+z*Math.sin(yaw),b=z*Math.cos(yaw)-x*Math.sin(yaw);return {x:350+a,y:345+y*Math.cos(pitch)-b*Math.sin(pitch),z:y*Math.sin(pitch)+b*Math.cos(pitch)};};
 const defs=svg('defs'),gradient=svg('radialGradient',{id:uid,cx:'35%',cy:'25%',r:'75%'});
 for(const [offset,color]of [[0,'--globe-light'],[.65,'--globe-body'],[1,'--globe-edge']])gradient.append(svg('stop',{offset,'stop-color':`var(${color})`}));defs.append(gradient);
 const base=svg('g',{'aria-hidden':'true',class:'atlas-globe-base'});
 base.append(svg('ellipse',{cx:350,cy:629,rx:180,ry:14,class:'atlas-globe-shadow'}),svg('path',{d:'M350 603 L350 627 M297 628 L403 628',class:'atlas-globe-stand'}),svg('ellipse',{cx:350,cy:345,rx:275,ry:258,transform:'rotate(-14 350 345)',class:'atlas-globe-holder'}),svg('ellipse',{cx:350,cy:345,rx:287,ry:270,transform:'rotate(-14 350 345)',class:'atlas-globe-rim'}),svg('circle',{cx:350,cy:345,r:215,fill:`url(#${uid})`,class:'atlas-globe-shell'}),svg('path',{d:'M192 272 A182 182 0 0 1 403 172',class:'atlas-globe-glint'}));
 const background=svg('g',{'aria-hidden':'true'}),mesh=svg('g',{'aria-hidden':'true',class:'atlas-globe-mesh'}),linkLayer=svg('g',{'aria-hidden':'true'}),nodeLayer=svg('g');
 const sparks=svg('g',{'aria-hidden':'true',class:'atlas-sparks'});root.replaceChildren(defs,base,mesh,background,linkLayer,sparks,nodeLayer);
 for(let i=0;i<6;i++){const n=svg('circle',{r:2.6,class:'atlas-spark'});sparks.append(n);particles.push(n);}
 for(let k=0;k<10;k++){
  const points=Array.from({length:73},(_,i)=>{const a=i*turn/72;if(k<6){const b=k*Math.PI/6;return [215*Math.cos(a)*Math.cos(b),215*Math.sin(a),215*Math.cos(a)*Math.sin(b)];}const y=(k-7.5)*75,r=Math.sqrt(215**2-y*y);return [r*Math.cos(a),y,r*Math.sin(a)];});
  const node=svg('path');grid.push({points,node});mesh.append(node);
 }
 function stopTween(){if(tween){const done=tween.done;tween=null;done();}}
 function schedule(){cancelAnimationFrame(frame);if(disposed)return;root.dataset.motion=state();if(state()!=='running'&&!tween)last=0;root.dataset.tour=presenting&&allowTour&&state()==='running'?'playing':'paused';const next=wantsMotion&&!reduce.matches,key=String(next)+reduce.matches;if(key!==motionState){motionState=key;onMotion(next);}if(visible&&!document.hidden&&(tween||state()==='running'))frame=requestAnimationFrame(tick);}
 function tick(now){if(disposed)return;if(now-last<32){frame=requestAnimationFrame(tick);return;}const elapsedMs=now-(last||now),dt=Math.min(60,elapsedMs);last=now;
  if(tween){const t=reduce.matches?1:Math.min(1,(now-tween.start)/650),e=1-(1-t)**3;yaw=tween.yaw+tween.delta*e;pitch=tween.pitch+(tween.targetPitch-tween.pitch)*e;if(t===1)stopTween();}
  else if(state()==='running'){yaw+=dt*.000035;phase=(phase+dt/7000)%1;if(presenting&&allowTour&&topics.length){elapsed+=elapsedMs;if(elapsed>=8000){elapsed%=8000;topicIndex=(topicIndex+1)%topics.length;onTopic(topics[topicIndex]);}}}
  paint();schedule();
 }
 let externalHover=null;
 function setHover(id){if(hover===id)return;hover=id;onHover(nodes.get(id)?.kind==='model'?id:null);paint();}
 function paint(){
  const focus=externalHover||hover;
  root.dataset.yaw=yaw.toFixed(5);root.dataset.motion=state();
  for(const r of grid)r.node.setAttribute('d',r.points.map((p,i)=>{const v=project(p);return `${i?'L':'M'}${v.x.toFixed(1)},${v.y.toFixed(1)}`;}).join(' '));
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
   const p=n.kind==='model'?n.fixed:map.get(n.id);map.set(n.id,p);n.screen=p;n.element.setAttribute('transform',`translate(${p.x.toFixed(2)} ${p.y.toFixed(2)})`);
   data(n.element,'dim',String(Boolean(focus&&n.id!==focus&&!linked.has(n.id))));n.element.dataset.depth=p.z.toFixed(2);
   if(n.kind!=='model')n.element.style.setProperty('--depth',(.38+.62*(p.z+215)/430).toFixed(3));
  }
  const occupied=[];
  for(const n of [...nodes.values()].filter(n=>n.kind!=='model').sort((a,b)=>(b.selected-a.selected)||(map.get(b.id).z-map.get(a.id).z))){
   const p=map.get(n.id);let shown=false;if(n.kind==='evidence'&&!n.hub&&!n.selected&&focus!==n.id&&!(allowTour&&n.id===topics[topicIndex]?.id)){n.labelElement.style.visibility='hidden';continue;}
   if(p.z>=0||n.selected||focus===n.id||allowTour&&n.id===topics[topicIndex]?.id)for(const dy of [-21,32,-45,56]){const box={x:p.x-n.labelWidth/2,y:p.y+dy-n.labelHeight,w:n.labelWidth,h:n.labelHeight};if(occupied.some(b=>box.x<b.x+b.w+8&&box.x+box.w+8>b.x&&box.y<b.y+b.h+5&&box.y+box.h+5>b.y))continue;n.text.setAttribute('y',dy);occupied.push(box);shown=true;break;}
   n.labelElement.style.visibility=shown?'visible':'hidden';
  }
  const active=[],litNodes=new Set();root.dataset.tour=presenting&&allowTour&&state()==='running'?'playing':'paused';root.dataset.topic=topics[topicIndex]?.id||'';
  const paths=new Map();
  for(const e of edges.values()){
   if(e.exit)continue;
   const ids=[e.from,...(e.via||[]),e.to],path=ids.map(id=>map.get(id));if(!path.every(Boolean))continue;const d=ribbonPath(path);
   const lit=allowTour?Boolean(topics.length&&e.topic===topics[topicIndex].id):!e.context&&e.kind!=='cooccurrence';
   const dim=Boolean(focus&&!ids.includes(focus)),group=e.context&&!lit||e.kind==='cooccurrence',key=[e.kind,e.color,e.displayScore,dim].join('|');
   if(group){if(!batches.has(key)){const p=e.node.cloneNode(false);p.classList.remove('atlas-edge');p.style.display='';p.dataset.active='false';p.dataset.dim=String(dim);batches.set(key,p);background.append(p);}paths.set(key,(paths.get(key)||'')+d);}else e.node.setAttribute('d',d);
   const display=group?'none':'';if(e.node.style.display!==display)e.node.style.display=display;
   if(lit)for(const id of ids)litNodes.add(id);data(e.node,'active',String(lit));data(e.node,'dim',String(dim));if(lit&&active.length<particles.length)active.push(e);
  }
  for(const [key,d]of paths)batches.get(key).setAttribute('d',d);
  for(const [key,p]of batches)if(!paths.has(key)){p.remove();batches.delete(key);}
  for(const n of nodes.values())data(n.element,'ambient',String(allowTour&&litNodes.has(n.id)));
  particles.forEach((n,i)=>{const e=active[i];n.style.display=e&&!reduce.matches?'':'none';if(!e||reduce.matches)return;const p=e.node.getPointAtLength(e.node.getTotalLength()*((phase+i/particles.length)%1));n.setAttribute('cx',p.x);n.setAttribute('cy',p.y);n.dataset.color=e.color||'teal';});
 }
 function pause(){presenting=false;wantsMotion=false;stopTween();paint();schedule();}
 function settle(delta,targetPitch=pitch){wantsMotion=false;stopTween();return new Promise(done=>{tween={yaw,pitch,delta,targetPitch,start:performance.now(),done};if(!visible||document.hidden||reduce.matches){yaw+=delta;pitch=targetPitch;stopTween();paint();}schedule();});}
 function focus(id){const n=nodes.get(id);if(!n||n.kind==='model')return Promise.resolve();const target=Math.atan2(n.xyz[2],n.xyz[0])-Math.PI/2;return settle(Math.atan2(Math.sin(target-yaw),Math.cos(target-yaw)),.22);}
 function nodeFor(row){
  let n=nodes.get(row.id);if(n)return n;
  const element=svg('g',{class:'atlas-node atlas-orbit-node',role:'button',tabindex:'-1','data-orbit-id':row.id}),hit=svg('circle',{class:'atlas-hit'}),dot=svg('circle',{class:'atlas-dot'}),title=svg('title'),label=svg('g',{class:'atlas-label'}),text=svg('text'),labelHit=svg('rect',{fill:'transparent'}),leader=svg('path',{class:'atlas-label-link'});
  label.append(labelHit,text);element.append(hit,dot,leader,label,title);nodeLayer.append(element);n={element,hit,dot,title,labelElement:label,text,labelHit,leader};nodes.set(row.id,n);
  element.onclick=event=>{if(n.kind==='model'&&(!moved||event.detail===0)){pause();activate(n);}};
  element.onpointerenter=e=>{if(e.pointerType!=='touch')setHover(n.id);};element.onpointerleave=()=>setHover(null);
  element.onfocus=()=>setHover(n.id);element.onblur=()=>setHover(null);
  element.onkeydown=event=>{const i=order.indexOf(n.id);if(event.key==='Enter'||event.key===' '){event.preventDefault();moved=false;pause();activate(n);return;}const j=event.key==='ArrowRight'||event.key==='ArrowDown'?(i+1)%order.length:event.key==='ArrowLeft'||event.key==='ArrowUp'?(i+order.length-1)%order.length:event.key==='Home'?0:event.key==='End'?order.length-1:null;if(j!==null){event.preventDefault();for(const other of nodes.values())other.element.tabIndex=-1;const next=nodes.get(order[j]);next.element.tabIndex=0;next.element.focus();}};
  return n;
 }
 function build(combined,links,nextMode,tourAllowed=true){
  allowTour=tourAllowed;
  const ids=new Set(combined.map(n=>n.id));
  for(const [id,n]of nodes)if(!ids.has(id)){n.element.remove();nodes.delete(id);}
  if(hover&&!ids.has(hover))hover=null;
  root.dataset.lens=nextMode;order=combined.map(n=>n.id);root.setAttribute('viewBox',compact.matches?'15 10 670 670':'-135 -140 970 970');
  const unit=(compact.matches?670:970)/Math.max(1,root.getBoundingClientRect().width);root.style.setProperty('--globe-text-size',12*unit+'px');
  for(const row of combined){
   const n=nodeFor(row);Object.assign(n,row);const layoutKey=JSON.stringify([unit,row.kind,row.label,row.shortLabel,row.angle,row.color,row.selected,row.related,row.muted,row.hub,row.strength]);if(n.layoutKey===layoutKey)continue;n.layoutKey=layoutKey;const model=n.kind==='model',a=row.angle??0;
   n.fixed={x:350+Math.cos(a)*275,y:345+Math.sin(a)*258,z:0};n.xyz=row.xyz||[0,0,0];
   n.element.dataset.layer=model?'holder':n.kind==='storage'?'storage':n.kind==='evidence'?'evidence':'architecture';n.element.dataset.hub=String(Boolean(n.hub));n.element.dataset.muted=String(Boolean(n.muted));n.element.dataset.related=String(Boolean(n.related));n.element.dataset.color=n.color||'teal';n.element.dataset.selected=String(Boolean(n.selected));n.element.setAttribute('aria-label',n.label);n.element.setAttribute('aria-pressed',String(Boolean(n.selected)));
   n.title.textContent=row.label;n.hit.setAttribute('r',model?8:Math.max(12,22*unit));n.dot.setAttribute('r',model?(n.selected?7:n.related?4.8:3.2):n.kind==='evidence'?(n.hub?10:3+3*(n.strength||.2)):8);
   if(model)n.element.dataset.modelId=n.id;else if(n.kind==='component')n.element.dataset.componentId=n.id;
   n.text.setAttribute('class',model?'atlas-node-label':'atlas-core-label');n.text.setAttribute('text-anchor','middle');n.text.setAttribute('x',0);n.text.setAttribute('y',-21);n.text.textContent=row.shortLabel||row.label;n.leader.setAttribute('d','');n.labelElement.removeAttribute('transform');
   n.labelHeight=14*unit;n.labelWidth=n.text.getComputedTextLength();n.labelHit.setAttribute('width',0);n.labelHit.setAttribute('height',0);
   if(model){const right=Math.cos(a)>=0,flip=right?0:180;n.labelElement.setAttribute('transform',`rotate(${a*180/Math.PI+flip})`);n.text.setAttribute('text-anchor',right?'start':'end');n.text.setAttribute('x',right?13:-13);n.text.setAttribute('y',4);n.text.style.fontSize=10*unit+'px';let limit=n.text.textContent.length;const full=n.text.textContent;while(n.text.getComputedTextLength()>150&&limit>10)n.text.textContent=full.slice(0,--limit)+'…';n.labelHit.setAttribute('x',right?10:-165);n.labelHit.setAttribute('y',-8*unit);n.labelHit.setAttribute('width',155);n.labelHit.setAttribute('height',15*unit);n.labelElement.style.visibility=compact.matches?'hidden':'visible';}
   n.element.tabIndex=n.id===(root.contains(document.activeElement)?document.activeElement.dataset.orbitId:order[0])?0:-1;
  }
  const edgeIds=new Set();for(const l of links){if(!ids.has(l.from)||!ids.has(l.to))continue;const key=(l.context?'context:':'')+l.kind+'|'+l.from+'|'+l.to+'|'+(l.via||[]).join('|');edgeIds.add(key);let e=edges.get(key);if(!e){e={node:svg('path',{class:'atlas-edge atlas-ribbon'})};edges.set(key,e);linkLayer.append(e.node);e.fresh=true;}if(e.exit){e.exit.cancel();e.exit=null;e.node.classList.add('atlas-edge');}Object.assign(e,l);e.node.dataset.from=l.from;e.node.dataset.to=l.to;e.node.dataset.kind=l.kind;e.node.dataset.context=String(Boolean(l.context));e.node.dataset.topic=l.topic||'';e.node.dataset.via=(l.via||[]).join('|');e.node.dataset.color=l.color||nodes.get(l.to).color||'slate';e.node.setAttribute('stroke-width',.6+3*(l.displayScore??l.score??50)/100);if(Number.isFinite(l.score))e.node.dataset.score=l.score;else delete e.node.dataset.score;e.node.style.setProperty('--strength',(l.displayScore??l.score??50)/100);}
  for(const [key,e]of edges)if(!edgeIds.has(key)&&!e.exit){if(reduce.matches||e.node.style.display==='none'){e.node.remove();edges.delete(key);}else{e.node.classList.remove('atlas-edge');e.exit=e.node.animate({opacity:0},{duration:180,fill:'forwards'});e.exit.onfinish=()=>{e.node.remove();edges.delete(key);};}}paint();
  for(const e of edges.values())if(e.fresh){e.fresh=false;if(!reduce.matches&&e.node.style.display!=='none')e.node.animate([{opacity:0},{opacity:getComputedStyle(e.node).opacity}],{duration:220,easing:'ease-out'});}schedule();
 }
 function nearest(e){const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(root.getScreenCTM().inverse());let best=null,distance=Infinity;for(const n of nodes.values())if(n.kind!=='model'){const v=n.screen||project(n.xyz),d=Math.hypot(p.x-v.x,p.y-v.y);if(d<distance&&d<=Number(n.hit.getAttribute('r'))){best=n;distance=d;}}return best;}
 root.onclick=e=>{if(moved||e.target.closest('[data-layer=holder]'))return;const n=nearest(e);if(n){pause();activate(n);}};
 const intersect=new IntersectionObserver(entries=>{visible=entries.at(-1).isIntersecting;if(!visible)stopTween();schedule();},{threshold:.1});intersect.observe(root);
 const visibility=()=>{if(document.hidden)stopTween();paint();schedule();};document.addEventListener('visibilitychange',visibility);reduce.addEventListener('change',visibility);
 root.onpointerenter=root.onfocusin=schedule;root.onpointerleave=()=>{drag=null;setHover(null);schedule();};root.onfocusout=()=>queueMicrotask(schedule);
 root.onpointerdown=e=>{if(e.button!==0)return;pause();moved=false;drag={x:e.clientX,y:e.clientY,yaw,pitch};};
 root.onpointermove=e=>{if(!drag){if(!e.target.closest('[data-layer=holder]')){setHover(nearest(e)?.id||null);}return;}const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)<7&&!moved)return;moved=true;wantsMotion=false;stopTween();root.setPointerCapture(e.pointerId);yaw=drag.yaw+dx/150;pitch=Math.max(-1,Math.min(1,drag.pitch+dy/220));paint();schedule();};root.onpointerup=root.onpointercancel=()=>{drag=null;};
 return {set:build,pause,highlight(id){externalHover=id;paint();},tour(rows){topics=rows;topicIndex=0;elapsed=0;onTopic(topics[0]);paint();},focus,pose:()=>({yaw,pitch}),restore(p){if(!Number.isFinite(p?.yaw)||!Number.isFinite(p?.pitch))return;presenting=false;wantsMotion=false;stopTween();yaw=p.yaw;pitch=Math.max(-1,Math.min(1,p.pitch));paint();schedule();},toggle(){wantsMotion=!wantsMotion;presenting=wantsMotion;stopTween();paint();schedule();},rotate:delta=>{pause();return settle(delta);},reset(){pause();return settle(-yaw,.32);},destroy(){disposed=true;for(const e of edges.values())e.exit?.cancel();stopTween();cancelAnimationFrame(frame);intersect.disconnect();document.removeEventListener('visibilitychange',visibility);reduce.removeEventListener('change',visibility);for(const name of ['onclick','onpointerdown','onpointermove','onpointerup','onpointercancel','onpointerenter','onpointerleave','onfocusin','onfocusout'])root[name]=null;}};
}
