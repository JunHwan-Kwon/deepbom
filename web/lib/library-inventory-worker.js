import {readHuggingFaceInventory} from './huggingface-inventory.js';
import {initializeNumericalWasm} from './numerical-wasm.js';
let readiness;
if(typeof self!=='undefined'&&typeof document==='undefined')self.onmessage=async({data})=>{try{readiness??=initializeNumericalWasm();await readiness;const inventory=await readHuggingFaceInventory(data.catalog,data.path,{onProgress:bytes=>self.postMessage({bytes})});self.postMessage({inventory});}catch(e){self.postMessage({error:e.message});}};
