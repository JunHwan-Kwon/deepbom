// A deterministic spherical layout, not an embedding or a lineage estimate.
const svg=(tag,attrs={},text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!=null)n.textContent=text;return n;};
export function modelOrbit(root,{activate}){
 let rows=[],links=[],mode='',yaw=0,pitch=.45,frame=0,drag=null,moved=false,disposed=false;
 const reduce=matchMedia('(prefers-reduced-motion:reduce)');
 function project([x,y,z]){const a=x*Math.cos(yaw)+z*Math.sin(yaw),b=z*Math.cos(yaw)-x*Math.sin(yaw),c=y*Math.cos(pitch)-b*Math.sin(pitch),d=y*Math.sin(pitch)+b*Math.cos(pitch);return {x:350+a,y:350+c,z:d};}
 function paint(){
  const focus=root.contains(document.activeElement)?document.activeElement.dataset.orbitId:null;
  const compact=matchMedia('(max-width:600px)').matches,width=compact?580:1060;root.replaceChildren();root.setAttribute('viewBox',compact?'60 60 580 580':'-180 -15 1060 730');
  const grid=svg('g',{'aria-hidden':'true',class:'atlas-orbit-grid'});root.append(grid);
  grid.append(svg('circle',{cx:350,cy:350,r:225}));
  for(let ring=0;ring<3;ring++){const points=Array.from({length:65},(_,i)=>{const a=i*Math.PI/32,c=Math.cos(a)*225,s=Math.sin(a)*225;return project(ring===0?[c,0,s]:ring===1?[c,s,0]:[0,c,s]);});grid.append(svg('path',{d:points.map((p,i)=>`${i?'L':'M'}${p.x},${p.y}`).join(' ')}));}
  const projected=rows.map((n,i)=>{const a=i*2*Math.PI/Math.max(1,rows.length),v=mode==='models'?[225*Math.cos(a),0,225*Math.sin(a)]:[180*Math.cos(a),120*Math.sin(a*2),180*Math.sin(a)];return {...n,...project(v)};}),byId=new Map(projected.map(n=>[n.id,n]));
  for(const l of links){const a=byId.get(l.from),b=byId.get(l.to);if(!a||!b)continue;const path=svg('path',{d:`M${a.x},${a.y} Q350,350 ${b.x},${b.y}`,class:'atlas-edge','data-kind':l.kind,'data-color':b.color,'stroke-width':1+4*(l.score??50)/100,'data-score':l.score??''});path.style.setProperty('--strength',(l.score??50)/100);root.append(path);}
  const items=[];
  for(const n of [...projected].sort((a,b)=>a.z-b.z)){
   const g=svg('g',{class:'atlas-node atlas-orbit-node','data-orbit-id':n.id,'data-color':n.color,'data-selected':String(Boolean(n.selected)),...(n.kind==='model'?{'data-model-id':n.id}:{'data-component-id':n.id}),role:'button',tabindex:items.length?'-1':'0','aria-label':n.label,'aria-pressed':String(Boolean(n.selected))});
   g.append(svg('circle',{cx:n.x,cy:n.y,r:Math.max(22,22*width/Math.max(1,root.getBoundingClientRect().width)),class:'atlas-hit'}),svg('circle',{cx:n.x,cy:n.y,r:n.selected?12:6+6*(n.strength??.5),class:'atlas-dot',opacity:.55+.45*(n.z+225)/450}),svg('title',{},n.label));
   g.onclick=()=>{if(!moved)activate(n);};items.push(g);n.element=g;root.append(g);
  }
  if(compact)for(const [i,n]of projected.entries())n.element.append(svg('text',{x:n.x,y:n.y-22,'text-anchor':'middle',class:'atlas-node-label'},n.selected?'●':i));
  else for(const right of [false,true]){const side=projected.filter(n=>(n.x>=350)===right).sort((a,b)=>a.y-b.y);side.forEach((n,i)=>{const x=right?610:90,y=160+(i+.5)*380/Math.max(1,side.length),label=svg('g',{class:'atlas-label'});label.append(svg('path',{class:'atlas-label-link',d:`M${n.x},${n.y} L${right?600:100},${y}`,'aria-hidden':'true'}),svg('rect',{x:right?x:x-245,y:y-22,width:245,height:44,fill:'transparent'}));const text=svg('text',{x,y:y+5,'text-anchor':right?'start':'end',class:'atlas-node-label'},n.label);label.append(text);n.element.append(label);let cap=36;while(text.getComputedTextLength()>245&&cap>8)text.textContent=n.label.slice(0,--cap)+'…';});}
  if(focus){const target=items.find(n=>n.dataset.orbitId===focus);if(target){items.forEach(n=>n.setAttribute('tabindex',n===target?'0':'-1'));target.focus({preventScroll:true});}}
  items.forEach((n,i)=>n.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();moved=false;n.onclick();return;}const j=e.key==='ArrowRight'||e.key==='ArrowDown'?(i+1)%items.length:e.key==='ArrowLeft'||e.key==='ArrowUp'?(i+items.length-1)%items.length:e.key==='Home'?0:e.key==='End'?items.length-1:null;if(j!==null){e.preventDefault();items.forEach((el,k)=>el.setAttribute('tabindex',k===j?'0':'-1'));items[j].focus();}});
 }
 function rotate(delta=0,targetPitch=pitch){cancelAnimationFrame(frame);const start=performance.now(),fromYaw=yaw,fromPitch=pitch;const tick=now=>{if(disposed)return;const t=reduce.matches?1:Math.min(1,(now-start)/320),ease=1-(1-t)**3;yaw=fromYaw+delta*ease;pitch=fromPitch+(targetPitch-fromPitch)*ease;paint();if(t<1)frame=requestAnimationFrame(tick);};tick(start);}
 root.onpointerdown=e=>{if(e.button!==0)return;moved=false;drag={x:e.clientX,y:e.clientY,yaw,pitch};};
 root.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)<6&&!moved)return;moved=true;cancelAnimationFrame(frame);root.setPointerCapture(e.pointerId);yaw=drag.yaw+dx/130;pitch=Math.max(-1.1,Math.min(1.1,drag.pitch+dy/180));paint();};
 root.onpointerup=root.onpointercancel=()=>{drag=null;};
 return {pause(){cancelAnimationFrame(frame);root.replaceChildren();},set(next,edges,nextMode){rows=next;links=edges;const changed=mode!==nextMode;mode=nextMode;rotate(changed?.45:0,mode==='models'?.45:-.4);},rotate,reset:()=>rotate(-yaw,.45),destroy(){disposed=true;cancelAnimationFrame(frame);root.onpointerdown=root.onpointermove=root.onpointerup=root.onpointercancel=null;}};
}
