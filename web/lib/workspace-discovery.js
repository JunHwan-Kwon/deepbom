import {profileFromSearchDocument} from './model-search-io.js';
import {searchScore} from './search-presentation.js';
const el=(tag,value)=>{const n=document.createElement(tag);if(value!=null)n.textContent=value;return n;};
let stop=()=>{};
export function mountWorkspaceDiscovery(root,analysis){
 stop();root.querySelector('[data-review-summary-action=similar]')?.remove();root.querySelector('#workspaceSimilarModels')?.remove();root.querySelector('.workspace-identity-answer')?.remove();let disposed=false;let worker=null,sequence=0,pending=new Map(),timer=null;
 const button=el('button','Similar public models');button.type='button';button.className='secondary-action';button.dataset.reviewSummaryAction='similar';button.setAttribute('aria-expanded','false');
 const panel=el('section');panel.id='workspaceSimilarModels';panel.className='workspace-similar';panel.hidden=true;
 const heading=el('h3','Similar public structures'),message=el('p'),results=el('div');heading.tabIndex=-1;button.setAttribute('aria-controls',panel.id);message.setAttribute('role','status');panel.append(heading,message,results);
 root.querySelector('.review-summary-actions')?.prepend(button);root.append(panel);
 function reveal(){panel.hidden=false;heading.focus({preventScroll:true});panel.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});}
 function terminate(){worker?.terminate();worker=null;clearTimeout(timer);for(const p of pending.values())p.reject(Error('Comparison cancelled.'));pending.clear();}
 stop=()=>{disposed=true;terminate();};
 const identity=el('section');identity.className='workspace-identity-answer';identity.setAttribute('aria-label','File identity in the public catalog');identity.append(el('strong','File identity'),el('p','Checking the recorded catalog for this file hash…'));root.querySelector('.review-summary-actions')?.before(identity);
 if(!/^[a-f0-9]{64}$/i.test(analysis.model_sha256||''))identity.replaceChildren(el('strong','File identity not checked'),el('p','This inspection does not contain a complete-file SHA-256. Structural comparison remains available.'));
 else fetch('/web/data/discovery.json',{credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(15000)}).then(async response=>{if(!response.ok)throw Error();const data=await response.json();if(data.schema!=='deepbom.entry_discovery.v1')throw Error();if(disposed)return;const matches=data.entries.filter(m=>analysis.model_sha256&&m.artifact_sha256===analysis.model_sha256);identity.replaceChildren(el('strong',matches.length?'Exact file identity found':'No exact file hash in this catalog'));
 for(const model of matches){const a=el('a',model.title);a.href=model.structure;identity.append(a,el('p',`Revision ${model.revision.slice(0,12)} · declared license ${model.license}. SHA-256 matches the selected file.`));}
 if(!matches.length)identity.append(el('p','Inspect the local findings or compare similar public structures below. A missing catalog entry does not determine the file’s origin.'));
 }).catch(()=>{if(!disposed)identity.replaceChildren(el('strong','Catalog identity not checked'),el('p','The public index is unavailable. Local inspection remains available.'));});
 const request=(operation,payload={})=>new Promise((resolve,reject)=>{const id=++sequence;pending.set(id,{resolve,reject});worker.postMessage({id,operation,payload});});
 async function compare(){
  reveal();button.setAttribute('aria-expanded','true');button.disabled=true;message.textContent='Comparing this inspection with the public structure catalog…';results.replaceChildren();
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
   const digest=profile.identity.artifact_sha256;
   const identical=/^[a-f0-9]{64}$/.test(digest||'')?catalog.models.filter(model=>model.artifact_sha256===digest):[];
   const identicalIds=new Set(identical.map(model=>model.id));
   const candidates=ranked.filter(row=>!identicalIds.has(row.id)).map(row=>({...row,score:searchScore(row.comparison)}));
   const rows=candidates.filter(row=>row.score.value>0).sort((a,b)=>Number(b.score.comparable==='graph')-Number(a.score.comparable==='graph')||b.score.value-a.score.value).slice(0,5);
   results.replaceChildren();message.textContent=`${catalog.models.length} public artifacts · ${catalog.catalog.snapshot}. Similarity compares structure; weight conversion is checked separately.`;
   if(identical.length){const same=el('section');same.className='identical-artifact';same.append(el('h4','Identical file in the catalog'),el('p','SHA-256 matches this file. Listed separately from similar structures.'));for(const model of identical){const open=el('a',model.repository);open.href=`/search/#model=${encodeURIComponent(model.id)}`;same.append(open);}results.append(same);}
   const coverageText=value=>Number.isFinite(value)?`${value.toFixed(2)}%`:'Not assessed';
   for(const row of rows){const model=models.get(row.id),card=el('article'),title=el('strong',model.repository),score=el('p',`${row.score.value.toFixed(2)}% · ${row.score.label}`),coverage=el('p',`Your structure covered: ${coverageText(row.score.metric.query_coverage)} · public candidate covered: ${coverageText(row.score.metric.candidate_coverage)}`),open=el('a','Inspect public model');open.href=`/search/#model=${encodeURIComponent(row.id)}`;card.dataset.similarModel=model.id;const compare=el('button','Compare with my file');compare.type='button';compare.onclick=()=>import('./workspace-comparison.js').then(m=>m.openCatalogComparison(row.id,null,row.score.comparable==='graph'?'skeleton':'tensor'));card.append(title,score,coverage,compare,open);results.append(card);}
   if(!rows.length)results.append(el('p',candidates.some(row=>row.score.value!=null)?'No shared structural features were found among the other catalog files.':'No comparable structure was available in this inspection. Use Search with a supported file or exported Artifact IR.'));
  }catch(error){message.textContent=error.message==='Comparison cancelled.'?'Comparison cancelled. You can try again.':'Could not compare this structure. Try again or use the full Search page.';results.replaceChildren();}
  finally{terminate();button.disabled=false;button.textContent='Similar public models';}
 }
 button.onclick=compare;
}
