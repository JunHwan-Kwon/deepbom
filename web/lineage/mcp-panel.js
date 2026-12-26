import {McpAppClient} from '../lib/mcp-app-client.js';
const mount=document.getElementById('lineageMount');let client=null,result=null,settings=null;
const share=document.createElement('button');share.type='button';share.textContent='Share result in chat';share.disabled=true;
const note=document.createElement('p');note.setAttribute('role','status');
function apply(args){settings=args?.arguments||args||{};for(const [key,id]of[['method','lineageMethod'],['policy','lineagePolicy']]){const s=document.getElementById(id);if(s&&[...s.options].some(o=>o.value===settings[key])){s.value=settings[key];s.dispatchEvent(new Event('change'));}}}
window.addEventListener('deepbom-lineage-result',({detail})=>{const {receipt,policy,summary,procedures}=detail;result={schema:'deepbom.lineage_chat_summary.v1',receipt_sha256:receipt.receipt_sha256,baseline_sha256:receipt.baseline.sha256,candidate_sha256:receipt.candidate.sha256,method:receipt.hypothesis.method,procedures:procedures||[],status:receipt.status,arithmetic:summary.arithmetic,values:summary.values,numerical:summary.numerical,coverage:summary.coverage,policy:policy?{id:policy.policy.id,decision:policy.decision,reasons:policy.reasons,result_sha256:policy.result_sha256}:null,boundary:receipt.interpretation_boundary};share.disabled=false;note.textContent='Comparison complete. Download the full receipt below, or share this bounded summary.';});
share.onclick=async()=>{if(!result)return;share.disabled=true;try{const text=JSON.stringify(result);if(window.openai?.sendFollowUpMessage)await window.openai.sendFollowUpMessage({prompt:'Interpret this completed DEEPBOM paired-file comparison. Preserve the computation, numerical and coverage boundaries.\n'+text});else if(client?.connected)await client.sendMessage({role:'user',content:[{type:'text',text}]});else throw Error('Chat sharing is unavailable in this host. Download the receipt instead.');note.textContent='Comparison summary shared.';}catch(e){note.textContent=e.message;}finally{share.disabled=!result;}};
try{
 const origin=new URL(import.meta.url).origin;
 if(typeof __DEEPBOM_LINEAGE_PANEL_HTML__!=='string')throw Error('Use the built MCP comparison panel.');
 globalThis.__deepbomLineageWorkerUrl=origin+'/mcp-lineage/worker.js';
 const doc=new DOMParser().parseFromString(__DEEPBOM_LINEAGE_PANEL_HTML__,'text/html'),panel=doc.getElementById('lineage');if(!panel)throw Error('Comparison panel is missing.');
 mount.replaceChildren(panel,share,note);panel.querySelector('#lineageSearch').hidden=true;
 await import('../search/lineage.js');
 window.addEventListener('deepbom-lineage-invalidated',()=>{result=null;share.disabled=true;note.textContent='Select files and compare before sharing a result.';});
 if(window.openai){apply(window.openai.toolInput||window.openai.toolOutput);window.addEventListener('openai:set_globals',e=>apply(e.detail?.globals?.toolInput));}
 else if(window.parent!==window){client=new McpAppClient({name:'DEEPBOM model comparison',version:'1'});client.ontoolinput=apply;await client.connect();if(settings)apply(settings);}
}catch(e){note.textContent=e.message;mount.append(note);}
