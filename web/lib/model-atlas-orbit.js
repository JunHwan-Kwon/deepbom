// One retained scene. Coordinates organize evidence; they are not learned embeddings.
const svg=(tag,attrs={},text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};
const turn=Math.PI*2;
let instance=0;
export function modelOrbit(root,{activate,onMotion=()=>{}}){
 const reduce=matchMedia('(prefers-reduced-motion:reduce)'),compact=matchMedia('(max-width:600px)'),uid='globe-'+ ++instance;
 const positions=new Map(),nodes=new Map(),edges=new Map(),grid=[];
 let anchor='',yaw=0,pitch=.32,frame=0,last=0,drag=null,moved=false,disposed=false,visible=false,motionState='',wantsMotion=true,tween=null,order=[],hover=null;
 const state=()=>tween?'settling':wantsMotion&&!reduce.matches&&visible&&!document.hidden&&!drag&&!root.matches(':hover')&&!root.contains(document.activeElement)?'running':'paused';
 const project=([x,y,z])=>{const a=x*Math.cos(yaw)+z*Math.sin(yaw),b=z*Math.cos(yaw)-x*Math.sin(yaw);return {x:350+a,y:345+y*Math.cos(pitch)-b*Math.sin(pitch),z:y*Math.sin(pitch)+b*Math.cos(pitch)};};
 const defs=svg('defs'),gradient=svg('radialGradient',{id:uid,cx:'35%',cy:'25%',r:'75%'});
 for(const [offset,color]of [[0,'--globe-light'],[.65,'--globe-body'],[1,'--globe-edge']])gradient.append(svg('stop',{offset,'stop-color':`var(${color})`}));defs.append(gradient);
 const base=svg('g',{'aria-hidden':'true',class:'atlas-globe-base'});
 base.append(svg('ellipse',{cx:350,cy:629,rx:180,ry:14,class:'atlas-globe-shadow'}),svg('path',{d:'M350 603 L350 627 M297 628 L403 628',class:'atlas-globe-stand'}),svg('ellipse',{cx:350,cy:345,rx:275,ry:258,transform:'rotate(-14 350 345)',class:'atlas-globe-holder'}),svg('ellipse',{cx:350,cy:345,rx:287,ry:270,transform:'rotate(-14 350 345)',class:'atlas-globe-rim'}),svg('circle',{cx:350,cy:345,r:215,fill:`url(#${uid})`,class:'atlas-globe-shell'}),svg('path',{d:'M192 272 A182 182 0 0 1 403 172',class:'atlas-globe-glint'}));
 const mesh=svg('g',{'aria-hidden':'true',class:'atlas-globe-mesh'}),linkLayer=svg('g',{'aria-hidden':'true'}),nodeLayer=svg('g');
 root.replaceChildren(defs,base,mesh,linkLayer,nodeLayer);
 for(let k=0;k<10;k++){
  const points=Array.from({length:73},(_,i)=>{const a=i*turn/72;if(k<6){const b=k*Math.PI/6;return [215*Math.cos(a)*Math.cos(b),215*Math.sin(a),215*Math.cos(a)*Math.sin(b)];}const y=(k-7.5)*75,r=Math.sqrt(215**2-y*y);return [r*Math.cos(a),y,r*Math.sin(a)];});
  const node=svg('path');grid.push({points,node});mesh.append(node);
 }
 function stopTween(){if(tween){const done=tween.done;tween=null;done();}}
 function schedule(){cancelAnimationFrame(frame);if(disposed)return;root.dataset.motion=state();const next=wantsMotion&&!reduce.matches,key=String(next)+reduce.matches;if(key!==motionState){motionState=key;onMotion(next);}if(visible&&!document.hidden&&(tween||state()==='running'))frame=requestAnimationFrame(tick);}
 function tick(now){if(disposed)return;if(now-last<32){frame=requestAnimationFrame(tick);return;}const dt=Math.min(60,now-(last||now));last=now;
  if(tween){const t=reduce.matches?1:Math.min(1,(now-tween.start)/650),e=1-(1-t)**3;yaw=tween.yaw+tween.delta*e;pitch=tween.pitch+(tween.targetPitch-tween.pitch)*e;if(t===1)stopTween();}
  else if(state()==='running')yaw+=dt*.000035;
  paint();schedule();
 }
 function paint(){
  root.dataset.yaw=yaw.toFixed(5);root.dataset.motion=state();
  for(const r of grid)r.node.setAttribute('d',r.points.map((p,i)=>{const v=project(p);return `${i?'L':'M'}${v.x.toFixed(1)},${v.y.toFixed(1)}`;}).join(' '));
  const map=new Map(),linked=new Set();if(hover)for(const e of edges.values())if(e.from===hover||e.to===hover){linked.add(e.from);linked.add(e.to);}
  for(const n of nodes.values()){
   const p=n.kind==='model'?n.fixed:project(n.xyz);map.set(n.id,p);n.element.setAttribute('transform',`translate(${p.x.toFixed(2)} ${p.y.toFixed(2)})`);
   n.element.dataset.dim=String(Boolean(hover&&n.id!==hover&&!linked.has(n.id)));n.element.dataset.depth=p.z.toFixed(2);
   if(n.kind!=='model')n.element.style.setProperty('--depth',(.38+.62*(p.z+215)/430).toFixed(3));
  }
  const occupied=[];
  for(const n of [...nodes.values()].filter(n=>n.kind!=='model').sort((a,b)=>(b.selected-a.selected)||(map.get(b.id).z-map.get(a.id).z))){
   const p=map.get(n.id);let shown=false;
   if(p.z>=0||n.selected||hover===n.id)for(const dy of [-21,32,-45,56]){const box={x:p.x-n.labelWidth/2,y:p.y+dy-n.labelHeight,w:n.labelWidth,h:n.labelHeight};if(occupied.some(b=>box.x<b.x+b.w+8&&box.x+box.w+8>b.x&&box.y<b.y+b.h+5&&box.y+box.h+5>b.y))continue;n.text.setAttribute('y',dy);occupied.push(box);shown=true;break;}
   n.labelElement.style.visibility=shown?'visible':'hidden';
  }
  for(const e of edges.values()){const a=map.get(e.from),b=map.get(e.to);if(a&&b)e.node.setAttribute('d',`M${a.x},${a.y} Q350,345 ${b.x},${b.y}`);e.node.dataset.dim=String(Boolean(hover&&e.from!==hover&&e.to!==hover));}
 }
 function settle(delta,targetPitch=pitch){wantsMotion=false;stopTween();return new Promise(done=>{tween={yaw,pitch,delta,targetPitch,start:performance.now(),done};if(!visible||document.hidden||reduce.matches){yaw+=delta;pitch=targetPitch;stopTween();paint();}schedule();});}
 function focus(id){const n=nodes.get(id);if(!n||n.kind==='model')return Promise.resolve();const target=Math.atan2(n.xyz[2],n.xyz[0])-Math.PI/2;return settle(Math.atan2(Math.sin(target-yaw),Math.cos(target-yaw)),.22);}
 function nodeFor(row){
  let n=nodes.get(row.id);if(n)return n;
  const element=svg('g',{class:'atlas-node atlas-orbit-node',role:'button',tabindex:'-1','data-orbit-id':row.id}),hit=svg('circle',{class:'atlas-hit'}),dot=svg('circle',{class:'atlas-dot'}),title=svg('title'),label=svg('g',{class:'atlas-label'}),text=svg('text'),labelHit=svg('rect',{fill:'transparent'}),leader=svg('path',{class:'atlas-label-link'});
  label.append(labelHit,text);element.append(hit,dot,leader,label,title);nodeLayer.append(element);n={element,hit,dot,title,labelElement:label,text,labelHit,leader};nodes.set(row.id,n);
  element.onclick=event=>{if(!moved||event.detail===0)activate(n);};
  element.onpointerenter=()=>{hover=n.id;paint();};element.onpointerleave=()=>{hover=null;paint();};
  element.onfocus=()=>{hover=n.id;paint();};element.onblur=()=>{hover=null;paint();};
  element.onkeydown=event=>{const i=order.indexOf(n.id);if(event.key==='Enter'||event.key===' '){event.preventDefault();moved=false;activate(n);return;}const j=event.key==='ArrowRight'||event.key==='ArrowDown'?(i+1)%order.length:event.key==='ArrowLeft'||event.key==='ArrowUp'?(i+order.length-1)%order.length:event.key==='Home'?0:event.key==='End'?order.length-1:null;if(j!==null){event.preventDefault();for(const other of nodes.values())other.element.tabIndex=-1;const next=nodes.get(order[j]);next.element.tabIndex=0;next.element.focus();}};
  return n;
 }
 function build(rows,links,nextMode,{interior=[],anchorId=''}={}){
  anchor=anchorId;const combined=[...rows,...interior.filter(n=>!rows.some(r=>r.id===n.id))],ids=new Set(combined.map(n=>n.id));
  for(const [id,n]of nodes)if(!ids.has(id)){n.element.remove();nodes.delete(id);}
  if(hover&&!ids.has(hover))hover=null;
  root.dataset.lens=nextMode;order=combined.map(n=>n.id);root.setAttribute('viewBox',compact.matches?'40 25 620 650':'-180 0 1060 700');
  const unit=(compact.matches?620:1060)/Math.max(1,root.getBoundingClientRect().width);root.style.setProperty('--globe-text-size',12*unit+'px');
  const models=combined.filter(n=>n.kind==='model'),parts=combined.filter(n=>n.kind==='component'),storage=combined.filter(n=>n.kind==='storage');
  for(const [i,row]of combined.entries()){
   const n=nodeFor(row);Object.assign(n,row);const model=n.kind==='model',a=model?-Math.PI/2+models.indexOf(row)*turn/models.length:.35+(row.slot??parts.indexOf(row))*2.399963229728653,e=(((row.slot??parts.indexOf(row))*3)%7-3)*.2,r=175,key=anchor+'|'+n.id;
   n.fixed={x:350+Math.cos(a)*275,y:345+Math.sin(a)*258,z:0};
   n.xyz=positions.get(key)||(n.kind==='storage'?[(storage.indexOf(row)-(storage.length-1)/2)*105,125,55]:[r*Math.cos(a)*Math.cos(e),r*Math.sin(e),r*Math.sin(a)*Math.cos(e)]);if(!model)positions.set(key,n.xyz);
   n.element.dataset.layer=model?'holder':n.kind==='storage'?'storage':'architecture';n.element.dataset.color=n.color||'teal';n.element.dataset.selected=String(Boolean(n.selected));n.element.setAttribute('aria-label',n.label);n.element.setAttribute('aria-pressed',String(Boolean(n.selected)));
   // The DOM label object is retained separately from the public row label.
   n.title.textContent=row.label;n.hit.setAttribute('r',Math.max(12,22*unit));n.dot.setAttribute('r',model?(n.selected?11:6):5+8*Math.sqrt(n.strength??.5));
   if(model)n.element.dataset.modelId=n.id;else if(n.kind==='component')n.element.dataset.componentId=n.id;
   n.text.setAttribute('class',model?'atlas-node-label':'atlas-core-label');n.text.setAttribute('text-anchor','middle');n.text.setAttribute('x',0);n.text.setAttribute('y',-21);n.text.textContent=model?(compact.matches?(n.selected?'●':models.indexOf(row)+1):row.label):(row.shortLabel||row.label.slice(0,32));n.leader.setAttribute('d','');
   n.labelHeight=14*unit;n.labelWidth=n.text.getComputedTextLength();n.labelHit.setAttribute('width',0);n.labelHit.setAttribute('height',0);
   n.element.tabIndex=n.id===(root.contains(document.activeElement)?document.activeElement.dataset.orbitId:order[0])?0:-1;
  }
  if(!compact.matches)for(const right of [false,true]){
   const side=[...nodes.values()].filter(n=>n.kind==='model'&&(n.fixed.x>=350)===right).sort((a,b)=>a.fixed.y-b.fixed.y);
   for(const [i,n]of side.entries()){const x=right?645:55,y=115+(i+.5)*455/side.length,dx=x-n.fixed.x,dy=y-n.fixed.y;n.leader.setAttribute('d',`M0,0 L${dx+(right?-10:10)},${dy}`);n.text.setAttribute('x',dx);n.text.setAttribute('y',dy+5);n.text.setAttribute('text-anchor',right?'start':'end');n.labelHit.setAttribute('x',right?dx:dx-210);n.labelHit.setAttribute('y',dy-22*unit);n.labelHit.setAttribute('width',210);n.labelHit.setAttribute('height',44*unit);let limit=n.title.textContent.length;while(n.text.getComputedTextLength()>210&&limit>8)n.text.textContent=n.title.textContent.slice(0,--limit)+'…';}
  }
  const edgeIds=new Set();for(const l of links){if(!ids.has(l.from)||!ids.has(l.to))continue;const key=l.kind+'|'+l.from+'|'+l.to;edgeIds.add(key);let e=edges.get(key);if(!e){e={node:svg('path',{class:'atlas-edge'})};edges.set(key,e);linkLayer.append(e.node);}Object.assign(e,l);e.node.dataset.kind=l.kind;e.node.dataset.color=nodes.get(l.to).color||'slate';e.node.setAttribute('stroke-width',.6+3*(l.score??50)/100);if(Number.isFinite(l.score))e.node.dataset.score=l.score;e.node.style.setProperty('--strength',(l.score??50)/100);}
  for(const [key,e]of edges)if(!edgeIds.has(key)){e.node.remove();edges.delete(key);}paint();schedule();
 }
 const intersect=new IntersectionObserver(entries=>{visible=entries.at(-1).isIntersecting;if(!visible)stopTween();schedule();},{threshold:.1});intersect.observe(root);
 const visibility=()=>{if(document.hidden)stopTween();schedule();};document.addEventListener('visibilitychange',visibility);reduce.addEventListener('change',visibility);
 root.onpointerenter=root.onfocusin=schedule;root.onpointerleave=()=>{drag=null;schedule();};root.onfocusout=()=>queueMicrotask(schedule);
 root.onpointerdown=e=>{if(e.button!==0)return;moved=false;drag={x:e.clientX,y:e.clientY,yaw,pitch};};
 root.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)<7&&!moved)return;moved=true;wantsMotion=false;stopTween();root.setPointerCapture(e.pointerId);yaw=drag.yaw+dx/150;pitch=Math.max(-1,Math.min(1,drag.pitch+dy/220));paint();schedule();};root.onpointerup=root.onpointercancel=()=>{drag=null;};
 return {set:build,focus,pose:()=>({yaw,pitch}),restore(p){if(!Number.isFinite(p?.yaw)||!Number.isFinite(p?.pitch))return;wantsMotion=false;stopTween();yaw=p.yaw;pitch=Math.max(-1,Math.min(1,p.pitch));paint();schedule();},toggle(){wantsMotion=!wantsMotion;stopTween();schedule();},rotate:delta=>settle(delta),reset(){return settle(-yaw,.32);},destroy(){disposed=true;stopTween();cancelAnimationFrame(frame);intersect.disconnect();document.removeEventListener('visibilitychange',visibility);reduce.removeEventListener('change',visibility);for(const name of ['onpointerdown','onpointermove','onpointerup','onpointercancel','onpointerenter','onpointerleave','onfocusin','onfocusout'])root[name]=null;}};
}
