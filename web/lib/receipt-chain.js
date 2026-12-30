import {validateWeightLineage} from './weight-lineage.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';
export const RECEIPT_CHAIN_SCHEMA='deepbom.receipt_chain.v1';
const digest=v=>sha256TextHex(canonicalJson(v));
export function linkReceipts(receipts,{previous=null}={}){
 if(!Array.isArray(receipts)||!receipts.length||receipts.length>128)throw Error('A chain accepts 1–128 ordered numerical receipts.');
 const prior=previous?validateReceiptChain(previous).steps:[];
 if(prior.length+receipts.length>128)throw Error('The chain exceeds 128 steps.');
 const steps=structuredClone(prior),seen=new Set(steps.map(s=>s.receipt.receipt_sha256));
 for(const receipt of receipts){
  validateWeightLineage(receipt);
  if(seen.has(receipt.receipt_sha256))throw Error('The same receipt cannot appear twice in a chain.');seen.add(receipt.receipt_sha256);
  const parent=steps.at(-1),continuous=!parent||parent.receipt.candidate.sha256===receipt.baseline.sha256;
  steps.push({previous_receipt_sha256:parent?.receipt.receipt_sha256??null,continuity:parent?(continuous?'linked':'artifact_mismatch'):'first_supplied_step',receipt:structuredClone(receipt)});
 }
 const body={schema:RECEIPT_CHAIN_SCHEMA,steps,status:steps.some(s=>s.continuity==='artifact_mismatch')?'broken':'linked_in_supplied_order',boundary:'Artifact identity continuity in a caller-supplied order. Original receipts are unchanged. No creation chronology, historical ancestry, complete version history, publisher authentication or conversion success is established by a link.'};
 return {...body,chain_sha256:digest(body)};
}
export function validateReceiptChain(record){
 if(!record||record.schema!==RECEIPT_CHAIN_SCHEMA||!Array.isArray(record.steps)||!record.steps.length||record.steps.length>128)throw Error('Unsupported receipt chain.');
 const rebuilt=linkReceipts(record.steps.map(s=>s.receipt));
 if(canonicalJson(record)!==canonicalJson(rebuilt))throw Error('Receipt chain content, parent binding or digest is invalid.');return record;
}
