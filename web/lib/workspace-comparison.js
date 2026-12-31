import {protectNavigation} from './navigation-protection.js';
import {rememberViewport} from './workspace-navigation.js';
import {scrollBehavior} from './motion.js';
import {setArtifactEntryPhase} from './artifact-entry.js';

let active=null;
export function hideComparison(){if(active)active.root.hidden=true;}
function comparisonLocation(nonce,replace=false){const url=new URL(location.href);url.hash='compare';history[replace?'replaceState':'pushState']({...history.state,deepbomComparison:nonce},'',url);}
const reveal=node=>{node.hidden=false;node.scrollIntoView({block:'start',behavior:scrollBehavior()});};
export function openCatalogComparison(id,peer=null,metric='skeleton'){
 if(!peer&&!window.dispatchEvent(new CustomEvent('deepbom:compare-public',{cancelable:true,detail:{id}})))return;
 openComparison(null,{id,peer,metric});
}
export function openLocalWeightComparison(file,options={}){
 if(file instanceof File)openComparison(file,options);
 else{const input=document.getElementById('artifactInputDisclosure');if(input)input.open=true;document.getElementById('fileInput')?.focus();}
}
function openComparison(file,{id,peer,metric,publicModelId=null,referenceFile=null,comparisonOptions={}}={}){
 if(!document.getElementById('comparisonWorkspaceStyles')){const link=document.createElement('link');link.id='comparisonWorkspaceStyles';link.rel='stylesheet';link.href=new URL('../comparison-workspace.css',import.meta.url).href;document.head.append(link);}
 const entry=document.getElementById('artifactEntry');if(entry?.dataset.phase==='running'){document.getElementById('homeSearchStatus').textContent='Wait for the current analysis to finish before opening another comparison.';return;}
 const key=JSON.stringify([id,peer,metric,publicModelId,comparisonOptions]);
 if(active?.key===key&&active.file===file&&active.referenceFile===referenceFile){if(history.state?.deepbomComparison!==active.nonce)comparisonLocation(active.nonce);reveal(active.root);return;}
 const replaceHistory=Boolean(history.state?.deepbomComparison);active?.cleanup();
 const returnToOrigin=rememberViewport(),root=document.createElement('section'),header=document.createElement('header'),back=document.createElement('button'),label=document.createElement('span'),message=document.createElement('p'),frame=document.createElement('iframe'),nonce=crypto.randomUUID();
 root.id='comparisonWorkspace';root.className='comparison-workspace';root.setAttribute('aria-label','Model comparison');
 const returnToWorkspace=()=>{root.hidden=true;if(returnToOrigin())return;const target=document.getElementById(id?'atlasSection':'artifactEntry');if(target){target.tabIndex=-1;target.scrollIntoView({block:'start',behavior:'instant'});target.focus({preventScroll:true});}};
 back.type='button';back.textContent='← Back to workspace';back.onclick=()=>{if(history.state?.deepbomComparison===nonce){history.back();return;}returnToWorkspace();};label.textContent=file?'Local file comparison':'Public model comparison';header.append(back,label);
 message.setAttribute('role','status');message.textContent='Preparing comparison…';frame.title='Model comparison';
 frame.src=file?'/search/?mode=compare&embed=workspace#'+new URLSearchParams({transfer:nonce,...(publicModelId?{public:publicModelId}:{})}):'/search/?embed=workspace#'+new URLSearchParams({model:id,metric,...(peer?{compare:peer}:{})});
 comparisonLocation(nonce,replaceHistory);
 const restore=()=>{const wasVisible=!root.hidden;root.hidden=history.state?.deepbomComparison!==nonce;if(!root.hidden)reveal(root);else if(wasVisible){returnToWorkspace();requestAnimationFrame(()=>{if(root.isConnected&&root.hidden)returnToWorkspace();});}};window.addEventListener('popstate',restore);
 root.append(header,message,frame);(document.getElementById('artifactInputDisclosure')||document.getElementById('dropzone')).after(root);reveal(root);
 let sizeObserver,themeObserver,busyObserver,timer,sizeFrame=0,syncingPair=false;
 const onArtifact=()=>{if(!syncingPair)cleanup();};
 const cleanup=()=>{protectNavigation('comparison',false);window.removeEventListener('popstate',restore);clearTimeout(timer);cancelAnimationFrame(sizeFrame);window.removeEventListener('message',receive);entry?.removeEventListener('artifact-file',onArtifact);sizeObserver?.disconnect();themeObserver?.disconnect();busyObserver?.disconnect();root.remove();active=null;};
 const receive=event=>{
  if(event.origin!==location.origin||event.source!==frame.contentWindow||event.data?.nonce!==nonce)return;
  if(event.data.type==='deepbom-comparison-ready')frame.contentWindow.postMessage({type:'deepbom-comparison-file',nonce,file,comparisonOptions,...(referenceFile instanceof File?{referenceFile}:{})},location.origin);
  if(event.data.type==='deepbom-comparison-received'){clearTimeout(timer);message.hidden=true;}
 };
 const failed=()=>{message.hidden=false;message.textContent='Comparison could not load. Return to the workspace and try again.';active?.cleanup===cleanup&&(active.key=null);};
 frame.onload=()=>{
  const child=frame.contentDocument;if(!child?.getElementById('lineage')){failed();return;}
  child.addEventListener('click',event=>{const a=event.target.closest?.('a[href]');if(!a||a.hasAttribute('download')||event.defaultPrevented)return;const url=new URL(a.href);if(url.origin!==location.origin||url.pathname!==child.location.pathname){a.target='_blank';a.rel='noopener noreferrer';}});
  child.documentElement.dataset.embedded='workspace';child.documentElement.dataset.paired=String(referenceFile instanceof File&&Boolean(entry));
  if(referenceFile&&entry)child.getElementById('lineageSwap').addEventListener('click',()=>{
   syncingPair=true;try{if(!entry.dispatchEvent(new Event('comparison-pair-swap',{cancelable:true}))){[active.file,active.referenceFile]=[active.referenceFile,active.file];}}finally{syncingPair=false;}
  },{capture:true});
  if(!file){clearTimeout(timer);message.hidden=true;}
  {const panel=child.getElementById('lineage'),status=child.getElementById('lineageStatus');let started=false;busyObserver=new MutationObserver(()=>{const busy=panel.getAttribute('aria-busy')==='true';protectNavigation('comparison',busy||!child.getElementById('lineageResult').hidden||!child.getElementById('comparisonPanel').hidden||child.getElementById('queryPanel').getAttribute('aria-busy')==='true');message.hidden=!busy;message.textContent=status.textContent;if(busy)started=true;if(started&&referenceFile&&entry){const phase=busy?'running':status.dataset.error==='true'?'error':child.getElementById('lineageResult').hidden?'ready':'complete';setArtifactEntryPhase(phase,{message:status.textContent});const run=document.getElementById('runAudit');if(run){run.disabled=busy;if(!busy&&phase!=='complete')run.textContent='View comparison';}}});busyObserver.observe(panel,{attributes:true,attributeFilter:['aria-busy']});busyObserver.observe(status,{childList:true,subtree:true});busyObserver.observe(child.getElementById('lineageResult'),{attributes:true,attributeFilter:['hidden']});for(const id of ['comparisonPanel','queryPanel'])busyObserver.observe(child.getElementById(id),{attributes:true,attributeFilter:['hidden','aria-busy']});}
  const sync=()=>{child.documentElement.dataset.theme=document.documentElement.dataset.theme||'';};sync();themeObserver=new MutationObserver(sync);themeObserver.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
  const main=child.querySelector('main');sizeObserver=new ResizeObserver(()=>{cancelAnimationFrame(sizeFrame);sizeFrame=requestAnimationFrame(()=>{frame.style.height=Math.ceil(main.getBoundingClientRect().height)+32+'px';});});sizeObserver.observe(main);
 };
 timer=setTimeout(failed,60000);window.addEventListener('message',receive);entry?.addEventListener('artifact-file',onArtifact);active={root,key,file,referenceFile,cleanup,nonce};
}
