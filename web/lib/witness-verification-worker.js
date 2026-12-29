import {validateAccumulatorAtlasDigests} from './accumulator-atlas.js';
import {validateRequantizationFidelityDigests} from './requantization-fidelity.js';
import {validateInputCounterexampleAnalysis} from './input-counterexample.js';
import {validatePreprocessingRealizabilityAnalysis} from './preprocessing-realizability.js';
const validators={input:validateInputCounterexampleAnalysis,preprocessing:validatePreprocessingRealizabilityAnalysis,accumulator:validateAccumulatorAtlasDigests,requantization:validateRequantizationFidelityDigests};
if(typeof self!=='undefined')self.onmessage=async({data})=>{
 try{const validate=validators[data.kind];if(!validate)throw Error('Unknown verification kind.');const result=await validate(data.analysis,data.modelBytes);self.postMessage({result});}
 catch(error){self.postMessage({error:error.message});}
};
