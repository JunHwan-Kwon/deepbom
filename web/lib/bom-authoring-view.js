import {buildBomVariant} from './bom-variants.js';
import {createBomInputController} from './bom-input-view.js';
const el=(tag,text)=>{const node=document.createElement(tag);if(text)node.textContent=text;return node};
export function mountBomAuthoring(container,{getEnvelope,buildDocument,deliver,initialInput=null,getAnalysis=null,initialVariant='extended'}){
 container.setAttribute('aria-label','BOM authoring');
 const title=el('h3','Create a BOM with publisher evidence');
 const help=el('p','Download SOURCES.md, let your agent complete it from your documents, then import that file. Declarations remain unverified; artifact hashes and claim sources are checked.');
 const select=el('select');select.setAttribute('aria-label','BOM standard');
 for(const [value,text]of [['cyclonedx-1.7','CycloneDX 1.7'],['spdx-2.3','SPDX 2.3'],['spdx-3.0.1','SPDX 3.0.1']]){const o=el('option',text);o.value=value;select.append(o)}
 const variant=el('select');variant.setAttribute('aria-label','BOM contents');for(const [value,text]of [['standard','Standard — native fields'],['extended','Extended — complete analysis']]){const o=el('option',text);o.value=value;variant.append(o)}variant.value=initialVariant;
 const input=el('input');input.type='file';input.accept='.md,.json,text/markdown,application/json';input.hidden=true;
 const buttons=Object.fromEntries([['bomInputTemplate','JSON template'],['bomInputProfile','Download SOURCES.md'],['bomInputChoose','Import SOURCES.md or JSON'],['bomInputClear','Clear declarations']].map(([key,text])=>{const b=el('button',text);b.type='button';b.dataset.action=key;return [key,b]}));
 const status=el('p');status.role='status';status.dataset.action='authoring-status';
 const actions=el('div');actions.append(select,variant,...Object.values(buttons),input);container.append(title,help,actions,status);
 const controller=createBomInputController({elements:{...buttons,bomInputStandard:select,bomInputFile:input,bomInputStatus:status},getEnvelope,buildDocument,ensureHash:async()=>{},isReady:()=>container.isConnected});
 const download=el('button','Download validated BOM');download.type='button';download.dataset.action='download-authored-bom';container.append(download);
 const exportDocument=async(standard)=>buildBomVariant(await controller.exportDocument(standard),{variant:variant.value,analysis:getAnalysis?.(),evidence:{envelope:await getEnvelope()}});
 const prepare=async()=>{download.disabled=true;try{const standard=select.value,doc=await exportDocument(standard);const {validateStandardBom}=await import('./bom-input.js');validateStandardBom(doc,standard);const name=variant.value+'.'+(standard==='cyclonedx-1.7'?'model.cdx.json':standard==='spdx-3.0.1'?'model.spdx3.jsonld':'model.spdx.json');await deliver(new Blob([JSON.stringify(doc,null,2)+'\n'],{type:standard==='cyclonedx-1.7'?'application/vnd.cyclonedx+json':standard==='spdx-3.0.1'?'application/ld+json':'application/spdx+json'}),name);}catch(e){status.textContent=e.message;}finally{download.disabled=false}};
 download.onclick=prepare;
 // Parent widgets finish attaching this panel synchronously before this microtask.
 controller.render();const ready=Promise.resolve().then(()=>{controller.render();return initialInput==null?true:controller.loadInput(initialInput)});
 return {...controller,ready,exportDocument,download:prepare};
}
