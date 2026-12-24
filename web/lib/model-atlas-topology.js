export const ATLAS_EVIDENCE = {"file":"atlas-evidence-065c0222910d5baa.json.gz","sha256":"83dc0a2f4e52363dd269d2b9ebecf030a2ab02b7f65c0be70931546ce924e28c","decoded_sha256":"065c0222910d5baaebcc5a9e0f438fd87831befe3124648174a31ed078de0c4e","bytes":31782,"decoded_bytes":346861,"snapshot":"2026-12-24-linked-variants-v1","index_sha256":"777ca30672e7b620c72e4c72cf28a19f00b165520ad2307c6785a2116a5d40f4"};
// Snapshot-wide incidence geometry. Coordinates organize evidence, not learned embeddings.
export const RELATIONS=[['structure','Compute patterns','blue'],['tensor','Tensor names + shapes','violet'],['storage','Storage formats','amber'],['declared','Declared lineage','teal'],['arithmetic','Weight comparisons','rose']];
const hash=s=>{let n=2166136261;for(const c of s)n=Math.imul(n^c.charCodeAt(0),16777619);return n>>>0;};
export function buildAtlasTopology(models,atlas,layout,features=[]){
 models=[...models].sort((a,b)=>a.id.localeCompare(b.id));
 const angles=new Map(layout.nodes.map(n=>[n.id,n.angle])),concepts=new Map(),points=new Map();
 const hubs=RELATIONS.map(([type,label,color],i)=>({id:'relation:'+type,type,label,color,kind:'evidence',hub:true,xyz:[130*Math.cos(i*2.4),95*Math.sin(i*1.8),130*Math.sin(i*2.4)],members:[]}));
 const add=(type,label,id,count=1)=>{const key=type+':'+label;if(!concepts.has(key))concepts.set(key,{id:key,type,label,color:hubs.find(h=>h.type===type).color,kind:'evidence',members:[]});const n=concepts.get(key);const prior=n.members.find(r=>r.id===id);if(prior)prior.count+=count;else n.members.push({id,count});};
 const feature=(key,id,count)=>{if(!points.has(key))points.set(key,{x:0,z:0,n:0});const p=points.get(key),a=angles.get(id);p.x+=Math.cos(a)*count;p.z+=Math.sin(a)*count;p.n+=count;};
 for(const m of models){
  const s=m.summary;
  for(const raw of s.graph?.operators||[]){const op=raw.split(':').at(-1),label=/conv/i.test(op)?'Convolution':/matmul|gemm|fully_connected/i.test(op)?'Matrix products':/pool|reduce/i.test(op)?'Pooling / reductions':/relu|clip|sigmoid|gelu|softmax/i.test(op)?'Activation operators':null;if(label)add('structure',label,m.id);}
  for(const key of new Set(s.graph?.width_independent||[]))feature('structure:'+key,m.id,1);
  const roles=new Map();for(const [key,count]of s.template_features||[]){feature('tensor:'+key,m.id,count);const [name]=JSON.parse(key),label=/attention|attn/i.test(name)?'Attention tensor names':/mlp|ffn|feed_forward/i.test(name)?'Feed-forward tensor names':/norm/i.test(name)?'Normalization tensor names':/embed/i.test(name)?'Embedding tensor names':/vision|visual/i.test(name)?'Vision tensor names':null;if(label)roles.set(label,(roles.get(label)||0)+count);}for(const [label,count]of roles)add('tensor',label,m.id,count);
  for(const dtype of s.dtypes||[])add('storage',dtype,m.id);
 }
 for(const f of features){if(concepts.has(f.id))throw Error('Duplicate atlas evidence');concepts.set(f.id,{...f,color:hubs.find(h=>h.type===f.type).color,kind:'evidence'});}
 for(const d of atlas.declarations){add('declared','Published parent declarations',d.child);for(const id of d.parents)add('declared','Published parent declarations',id);}
 for(const c of atlas.comparisons)for(const id of [c.from,c.to])add('arithmetic','File-bound comparison receipts',id);
 const xyz=(type,key,members)=>{const hub=hubs.find(h=>h.type===type),a=hash(key)/2**32*Math.PI*2,mean=members.reduce((v,m)=>{const t=angles.get(m.id);return [v[0]+Math.cos(t),v[1]+Math.sin(t)];},[0,0]),n=Math.max(1,members.length);return [hub.xyz[0]*.55+mean[0]/n*65+Math.cos(a)*50,hub.xyz[1]*.65+Math.sin(a*3)*55,hub.xyz[2]*.55+mean[1]/n*65+Math.sin(a)*50];};
 const nodes=[...hubs,...[...concepts.values()].sort((a,b)=>a.id.localeCompare(b.id))];
 for(const c of concepts.values())c.xyz=xyz(c.type,c.id,c.members);
 for(const h of hubs){const ids=new Set();for(const c of concepts.values())if(c.type===h.type)for(const m of c.members)ids.add(m.id);if(h.type==='structure')for(const m of models)if(m.summary.graph)ids.add(m.id);if(h.type==='tensor')for(const m of models)if(m.summary.template_features?.length)ids.add(m.id);h.members=[...ids].sort().map(id=>({id,count:1}));}
 for(let pass=0;pass<24;pass++)for(let i=0;i<nodes.length;i++)for(let j=i+1;j<nodes.length;j++){const a=nodes[i],b=nodes[j],v=a.xyz.map((x,k)=>x-b.xyz[k]),d=Math.hypot(...v);if(d>0&&d<32)for(let k=0;k<3;k++){const delta=v[k]/d*(32-d)*.3;if(!a.hub)a.xyz[k]+=delta;if(!b.hub)b.xyz[k]-=delta;}}
 const edges=[];for(const a of concepts.values())for(const b of concepts.values()){if(a.id>=b.id)continue;const shared=a.members.filter(m=>b.members.some(n=>n.id===m.id)).length;if(shared)edges.push({from:a.id,to:b.id,shared,total:a.members.length+b.members.length-shared,score:100*shared/(a.members.length+b.members.length-shared)});}
 const position=(type,key)=>{const p=points.get(type+':'+key),hub=hubs.find(h=>h.type===type),a=hash(key)/2**32*Math.PI*2;return [hub.xyz[0]*.55+(p?p.x/p.n:0)*80+Math.cos(a)*45,hub.xyz[1]*.5+Math.sin(a*3)*65,hub.xyz[2]*.55+(p?p.z/p.n:0)*80+Math.sin(a)*45];};
 return {public:{nodes,edges,layout:layout.nodes.map(n=>({id:n.id,angle:n.angle})),method:'snapshot-incidence.v1'},position};
}
