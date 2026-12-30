import {initializeNumericalWasm} from './numerical-wasm.js';
import {parseStrictJson} from './metadata-model-adapters.js';
import {buildReviewerRecord,expandReviewDocuments,attachReviewerFileChecks} from './reviewer-evidence.js';
import {sha256FileHex} from './hash.js';
import {linkReceipts} from './receipt-chain.js';
let readiness;
if(typeof self!=='undefined'&&typeof document==='undefined')self.onmessage=async({data})=>{
 try{
  readiness??=initializeNumericalWasm();await readiness;
  const docs=data.files.map(f=>({name:f.name,document:parseStrictJson(f.text)}));
  let record=buildReviewerRecord(docs,{declaration:data.declaration?parseStrictJson(data.declaration):undefined});
  if(data.artifacts?.length){
   if(data.artifacts.length>64)throw Error('At most 64 original files can be checked.');
   const checks=[];for(const [i,file]of data.artifacts.entries()){self.postMessage({id:data.id,progress:`Hashing original file ${i+1}/${data.artifacts.length}: ${file.name}`});checks.push({filename:file.name,bytes:file.size,sha256:await sha256FileHex(file)});}
   record=attachReviewerFileChecks(record,checks);
  }
  const receipts=expandReviewDocuments(docs).map(d=>d.document).filter(d=>d.schema==='deepbom.weight_lineage.v1');
  const candidates=new Set(receipts.map(r=>r.candidate.sha256));
  const chain=receipts.length&&candidates.size===receipts.length?linkReceipts(receipts):null;
  self.postMessage({id:data.id,record,chain,documents:docs});
 }catch(error){self.postMessage({id:data.id,error:error.message});}
};
