export const displayedStrength=(score,mode,maximum=100)=>Number.isFinite(score)?minimumStrength(mode==='relative'&&maximum>0?score/maximum*100:score):null;
export const minimumStrength=value=>Number.isFinite(Number(value))?Math.max(0,Math.min(100,Number(value))):0;
export const strongRelations=(rows,minimum,field='score')=>rows.filter(r=>Number.isFinite(r[field])&&r[field]>0&&r[field]>=minimumStrength(minimum));
// Context ribbons show shared recorded evidence, never inferred ancestry.
export function atlasRelationships(atlas){
 const links=[],topics=[],angles=new Map(atlas.topology.layout.map(n=>[n.id,n.angle]));
 for(const n of atlas.topology.nodes.filter(n=>!n.hub)){
  const members=[...n.members].sort((a,b)=>angles.get(a.id)-angles.get(b.id)),before=links.length;
  const add=(from,to,kind='membership')=>links.push({from,to,kind,via:to===n.id?[]:[n.id],color:n.color,topic:n.id,context:true});
  if(n.type==='declared')for(const d of atlas.declarations)for(const p of d.parents)add(p,d.child,'declared');
  else if(n.type==='arithmetic')for(const c of atlas.comparisons)add(c.from,c.to,'arithmetic');
  else if(members.length===1)add(members[0].id,n.id);
  else for(let i=0;i<Math.ceil(members.length/2);i++)add(members[i].id,i===members.length-1-i?n.id:members[members.length-1-i].id);
  if(links.length>before)topics.push({id:n.id,label:n.label,color:n.color,description:n.basis?`${members.length} models · ${n.basis}. ${n.description}`:n.type==='declared'?'Publisher-declared parent connections; historical derivation is not verified.':n.type==='arithmetic'?'File-bound comparison receipts; inspect the procedure, scope and outcome.':`${members.length} indexed models record ${n.label.toLowerCase()}. Shared evidence is not proof of ancestry.`});
 }
 // Alternate evidence types, so the ambient tour does not spend a minute on dtypes.
 topics.sort((a,b)=>a.id.localeCompare(b.id));const groups=new Map();for(const t of topics){const type=t.id.split(':')[0];if(!groups.has(type))groups.set(type,[]);groups.get(type).push(t);}const tour=[];while(tour.length<topics.length)for(const rows of groups.values())if(rows.length)tour.push(rows.shift());
 return {links,topics:tour};
}
function controls(points,i){
 const a=points[i-1],b=points[i],prev=points[i-2],next=points[i+1];
 return [a,prev?{x:a.x+(b.x-prev.x)*.22,y:a.y+(b.y-prev.y)*.22}:{x:a.x*.55+350*.45,y:a.y*.55+345*.45},next?{x:b.x-(next.x-a.x)*.22,y:b.y-(next.y-a.y)*.22}:{x:b.x*.55+350*.45,y:b.y*.55+345*.45},b];
}
export function ribbonPoint(points,t){
 const position=Math.min(1,Math.max(0,t))*(points.length-1),i=Math.min(points.length-1,Math.floor(position)+1),u=position-i+1,v=1-u,[a,b,c,d]=controls(points,i);
 return Object.fromEntries(['x','y'].map(k=>[k,v*v*v*a[k]+3*v*v*u*b[k]+3*v*u*u*c[k]+u*u*u*d[k]]));
}
export function ribbonPath(points){
 if(!points.length)return '';
 let d=`M${points[0].x},${points[0].y}`;
 for(let i=1;i<points.length;i++){
  const [,c,e,b]=controls(points,i);
  d+=` C${c.x},${c.y} ${e.x},${e.y} ${b.x},${b.y}`;
 }
 return d;
}
