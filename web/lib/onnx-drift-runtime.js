import * as ort from 'onnxruntime-web/wasm';
import {loadOnnxBenchmark} from './runtime-module-loader.js';
// Adapt ORT to the same bounded observer used by LiteRT. No model upload.
export function createOnnxDriftRuntime() {
  return {
    onnx: true, version: ort.env.versions?.web ?? null, mode: 'single-thread-wasm',
    ensure: () => loadOnnxBenchmark(),
    async loadCore() { return {
      Tensor: {fromTypedArray(data,shape) { return {data,shape,delete(){}}; }},
      async loadAndCompile(bytes) {
        const session = await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
        const details = (names, metadata) => names.map((name,i) => ({name,dtype:metadata[i].type,shape:metadata[i].shape}));
        return {
          getInputDetails: () => details(session.inputNames,session.inputMetadata),
          getOutputDetails: () => details(session.outputNames,session.outputMetadata),
          delete: () => session.release(),
          async run(inputs) {
            const feeds={}; let result;
            try {
              inputs.forEach((input,i) => { feeds[session.inputNames[i]]=new ort.Tensor(session.inputMetadata[i].type,input.data,input.shape); });
              result=await session.run(feeds);
              return session.outputNames.map(name => { const tensor=result[name]; return {data:async()=>tensor.data,type:{layout:{dimensions:tensor.dims}},delete:()=>tensor.dispose()}; });
            } catch(error) {Object.values(result||{}).forEach(t=>t.dispose());throw error;}
            finally {Object.values(feeds).forEach(t=>t.dispose());}
          },
        };
      },
    }; },
  };
}
