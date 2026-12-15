import {profileFromSearchDocument} from './model-search-io.js';
import {searchScore} from './search-presentation.js';
const el=(tag,value)=>{const n=document.createElement(tag);if(value!=null)n.textContent=value;return n;};
let stop=()=>{};
export function mountWorkspaceDiscovery(root,analysis){
 stop();root.querySelector('[data-review-summary-action=similar]')?.remove();root.querySelector('#workspaceSimilarModels')?.remove();let worker=null,sequence=0,pending=new Map(),timer=null;
 const button=el('button','Similar public models');button.type='button';button.className='secondary-action';button.dataset.reviewSummaryAction='similar';button.setAttribute('aria-expanded','false');
 const panel=el('section');panel.id='workspaceSimilarModels';panel.className='workspace-similar';panel.hidden=true;
 const heading=el('h3','Similar public structures'),message=el('p'),results=el('div');message.setAttribute('role','status');panel.append(heading,message,results);
 root.querySelector('.review-summary-actions')?.prepend(button);root.append(panel);
 function terminate(){worker?.terminate();worker=null;clearTimeout(timer);for(const p of pending.values())p.reject(Error('Comparison cancelled.'));pending.clear();}
 stop=terminate;
 const request=(operation,payload={})=>new Promise((resolve,reject)=>{const id=++sequence;pending.set(id,{resolve,reject});worker.postMessage({id,operation,payload});});
 async function compare(){
  panel.hidden=false;button.setAttribute('aria-expanded','true');button.disabled=true;message.textContent='Comparing this inspection with the public structure catalog…';results.replaceChildren();
  const cancel=el('button','Cancel comparison');cancel.type='button';cancel.onclick=terminate;results.append(cancel);
  try{
   worker=new Worker('/search/search-worker.js',{type:'module'});
   worker.onmessage=({data})=>{const p=pending.get(data.id);if(!p)return;if(data.type==='status'){message.textContent=data.message;return;}pending.delete(data.id);data.type==='error'?p.reject(Error(data.message)):p.resolve(data.result);};
   worker.onerror=()=>{message.textContent='Comparison could not finish. Try again or open Search.';terminate();};
   timer=setTimeout(terminate,180000);
   const catalog=await request('init');
   const profile=await profileFromSearchDocument(analysis,{filename:analysis.filename||'Your file'});
   profile.identity.artifact_sha256=analysis.model_sha256;
   profile.scope={...profile.scope,source:'local_workspace_inspection',structure:'Current static inspection; comparison covers its decoded structure'};
   const {ranked}=await request('query',{profile});
   const models=new Map(catalog.models.map(m=>[m.id,m]));
   const rows=ranked.map(row=>({...row,score:searchScore(row.comparison)})).filter(row=>row.score.value!=null).sort((a,b)=>Number(b.score.comparable==='graph')-Number(a.score.comparable==='graph')||b.score.value-a.score.value).slice(0,5);
   results.replaceChildren();message.textContent=`${catalog.models.length} public artifacts · ${catalog.catalog.snapshot}. Similarity compares structure; weight conversion is checked separately.`;
   for(const row of rows){const model=models.get(row.id),card=el('article'),title=el('strong',model.repository),score=el('p',`${row.score.value.toFixed(2)}% · ${row.score.label}`),coverage=el('p',`Your structure covered: ${row.score.metric.query_coverage?.toFixed(2)??'not assessed'}% · public candidate covered: ${row.score.metric.candidate_coverage?.toFixed(2)??'not assessed'}%`),open=el('a','Inspect public model');open.href=`/search/#model=${encodeURIComponent(row.id)}`;card.append(title,score,coverage,open);results.append(card);}
   if(!rows.length)results.append(el('p','No comparable structure was available in this inspection. Use Search with a supported file or exported Artifact IR.'));
  }catch(error){message.textContent=error.message==='Comparison cancelled.'?'Comparison cancelled. You can try again.':'Could not compare this structure. Try again or use the full Search page.';results.replaceChildren();}
  finally{terminate();button.disabled=false;button.textContent='Compare public structures again';}
 }
 button.onclick=compare;
}
