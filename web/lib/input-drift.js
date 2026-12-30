import {createOnnxInputDomainReader} from './onnx-input-domain.js';
import {outputRealValues, outputTop1, driftOutputText} from './drift-output.js';
// Bounded, descriptive execution protocol. No learned thresholds or release verdict.
export const INPUT_DRIFT_PROTOCOL = "deepbom.input_drift.zero_alternating.v1";
const TYPES = { FLOAT32: Float32Array, INT8: Int8Array, UINT8: Uint8Array };
export const INPUT_DRIFT_LIMIT = 4_000_000;

export function imageInputLayout(input) {
  const s = input?.shape;
  if (!Array.isArray(s) || s.length !== 4 || !s.every(v => Number.isInteger(v) && v > 0)) return null;
  if ([1, 3, 4].includes(s[3]) && s[1] > 4 && s[2] > 4) return "NHWC";
  if ([1, 3, 4].includes(s[1]) && s[2] > 4 && s[3] > 4) return "NCHW";
  return null;
}

// Worker messages retain only the runtime contract, never the full tensor ledger.
// Keep exclusion flags here so single-file and paired execution use one boundary.
export function inputDriftRuntimeContract(analysis) {
  const inputDomain=createOnnxInputDomainReader(analysis);
  return {
    format: analysis.format, model_name: analysis.model_name,
    inputs: analysis.inputs?.map(input=>({...input,input_domain_quantizers:inputDomain(input)})), outputs: analysis.outputs,
    ops: (analysis.ops || []).map(op => ({name: op.name})),
    tensors: (analysis.tensors || []).filter(t =>
      t.external_data?.length || t.data_location === 'EXTERNAL' || t.external_data_location
    ).map(t => ({external_data: t.external_data, data_location: t.data_location,
      external_data_location: t.external_data_location})),
  };
}

export function inputDriftAvailability(analysis, payloadLoaded = true) {
  if (!analysis) return { ready: false, reason: "Inspect a model to prepare a local input drift check." };
  if (!["tflite", "onnx"].includes(analysis.format)) return { ready: false, reason: "Local input drift supports TFLite and ONNX files. Static inspection remains available for this format." };
  if (!payloadLoaded) return { ready: false, reason: "Load the complete model file to run local input drift." };
  if ((analysis.ops || []).some(op => /(?:VARIABLE|VAR_HANDLE|CALL_ONCE|RNN|LSTM|RANDOM|MULTINOMIAL)/.test(String(op.name || "").toUpperCase()))) return { ready: false, reason: "Stateful or stochastic operators need an explicit reset and input protocol before measuring input drift." };
  if (!analysis.inputs?.length) return { ready: false, reason: "No executable input contract is recorded." };
  if (analysis.format === 'onnx' && (analysis.tensors || []).some(t => t.external_data?.length || t.data_location === 'EXTERNAL' || t.external_data_location)) return {ready:false,reason:'External ONNX weights require a complete runtime file binding; use a self-contained model for input drift.'};
  let total = 0;
  for (const input of analysis.inputs) {
    if (!TYPES[input.dtype]) return { ready: false, reason: `Synthetic drift is not defined for ${input.dtype} inputs; integer token IDs and control inputs need a prepared input contract.` };
    if (input.shape?.includes(0)) return { ready: false, reason: "A recorded input has a zero-length dimension; this drift protocol requires nonempty inputs." };
    if (!input.shape?.length || !input.shape.every(v => Number.isInteger(v) && v > 0)) return { ready: false, reason: "Resolve all input dimensions before running local drift." };
    total += input.shape.reduce((a, b) => a * b, 1);
    if (!Number.isSafeInteger(total) || total > INPUT_DRIFT_LIMIT) return { ready: false, reason: "The recorded inputs exceed the local drift limit of four million values." };
    if (input.dtype !== "FLOAT32") {
      const zp = input.zero_point_sample;
      const scales = input.scale_sample;
      const [lo, hi] = input.dtype === "UINT8" ? [0, 255] : [-128, 127];
      if (((input.quant_scales ?? input.scale_count ?? 1) !== 1) || (input.quant_zero_points ?? zp?.length) !== 1 || zp?.length !== 1 || !Number.isInteger(zp[0]) || zp[0] < lo || zp[0] > hi || scales?.length !== 1 || !(scales[0] > 0) || !Number.isFinite(scales[0])) {
        return { ready: false, reason: "Quantized input drift requires one valid scale and zero point per input." };
      }
    }
  }
  return { ready: true, image_layout: imageInputLayout(analysis.inputs[0]), reason: "Two local WASM runs. No sign-in or upload. First use also loads the runtime; duration depends on this model and device." };
}

export function driftInputPair(input, perturb = true, baselineMode = 'zero', domain = {}) {
  if (!['zero','seeded'].includes(baselineMode)) throw Error('Choose a recorded synthetic baseline.');
  const check = inputDriftAvailability({ format: "tflite", inputs: [input] });
  if (!check.ready) throw new Error(check.reason);
  const n = input.shape.reduce((a, b) => a * b, 1);
  const baseline = new TYPES[input.dtype](n);
  const quantized=input.dtype!=="FLOAT32", lo=input.dtype==='UINT8'?0:input.dtype==='INT8'?-128:-Infinity, hi=input.dtype==='UINT8'?255:input.dtype==='INT8'?127:Infinity;
  const range=domain.realRange||[-.5,.5];
  const bounded=Boolean(domain.realRange&&baselineMode==='seeded');
  const bounds=bounded?(quantized?range.map((v,i)=>(i?Math.floor:Math.ceil)(v/input.scale_sample[0]+input.zero_point_sample[0])):range):[lo,hi];
  let state=20261223, baselineClipped=0, adjusted=0;
  baseline.fill(quantized?input.zero_point_sample[0]:0);
  if(baselineMode==='seeded')for(let i=0;i<n;i++) {
    state^=state<<13;state^=state>>>17;state^=state<<5;
    const real=range[0]+(state>>>0)/4294967296*(range[1]-range[0]);
    const value=quantized?Math.round(real/input.scale_sample[0]+input.zero_point_sample[0]):real;
    baseline[i]=Math.max(bounds[0],Math.min(bounds[1],value));if(value<bounds[0]||value>bounds[1])baselineClipped++;
  }
  const changed = baseline.slice();
  const step = Math.max(1, Math.ceil(n / 2048));
  const epsilon = quantized ? Math.max(1,Math.ceil((domain.realStep||input.scale_sample[0])/input.scale_sample[0])) : domain.realStep||0.01;
  if(bounded&&bounds[1]-bounds[0]<epsilon)throw Error('The shared input interval cannot fit this step on the input storage grid. Supply explicitly bound inputs.');
  let touched = 0, clipped = 0, l2 = 0;
  if (perturb) for (let i = 0, ordinal = 0; i < n; i += step, ordinal++) {
    let proposed = baseline[i] + (ordinal % 2 ? -epsilon : epsilon);
    if(bounded&&(proposed<bounds[0]||proposed>bounds[1])){
      proposed=baseline[i]-(ordinal%2?-epsilon:epsilon);
      if(proposed<bounds[0]||proposed>bounds[1]){
        baseline[i]=ordinal%2?bounds[1]:bounds[0];adjusted++;
        proposed=baseline[i]+(ordinal%2?-epsilon:epsilon);
      }
    }
    changed[i] = Math.max(bounds[0], Math.min(bounds[1], proposed));
    if (changed[i] !== baseline[i]) touched++;
    if (proposed < lo || proposed > hi) clipped++;
    l2 = Math.hypot(l2, changed[i] - baseline[i]);
  }
  if(bounded&&[baseline,changed].some(values=>values.some(v=>v<bounds[0]||v>bounds[1])))throw Error('FLOAT32 rounding leaves the shared input interval. Supply explicitly bound inputs.');
  return { baseline, changed, contract: { baseline:{mode:baselineMode,code_rounding:quantized?'nearest; ties toward positive infinity':null,seed:baselineMode==='seeded'?20261223:null,generator:baselineMode==='seeded'?'xorshift32':null,requested_real_range:baselineMode==='seeded'?[...range]:[0,0],range_basis:domain.basis||'generic_synthetic_fallback',clipped_coordinates:baselineClipped,boundary_adjusted_coordinates:adjusted}, name: input.name, dtype: input.dtype, shape: [...input.shape], scale: input.scale_sample?.[0] ?? null, zero_point: input.zero_point_sample?.[0] ?? null, total_values: n, changed_values: touched, clipped_coordinates: clipped, stride: step, requested_step: epsilon, actual_l2: l2, unit: input.dtype === "FLOAT32" ? "raw input value" : "stored input code" } };
}

export function outputDriftObservation(left, right) {
  if (!left?.length || left.length !== right?.length) throw new Error("Output lengths do not match or are empty.");
  let norm = 0, baseNorm = 0, max = 0, sum = 0;
  for (let i = 0; i < left.length; i++) {
    const a = Number(left[i]), b = Number(right[i]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) throw new Error("A runtime output contains a non-finite value; drift is not assessable.");
    const delta = Math.abs(b - a);
    norm = Math.hypot(norm, delta); baseNorm = Math.hypot(baseNorm, a);
    max = Math.max(max, delta); sum += delta;
  }
  const rms = norm / Math.sqrt(left.length), baseline_rms = baseNorm / Math.sqrt(left.length);
  const mean_abs = sum / left.length;
  if (![rms, baseline_rms, max, mean_abs].every(Number.isFinite)) throw new Error("Output drift exceeds the numeric range of this observer.");
  const relative_rms = baseline_rms > 0 ? rms / baseline_rms : null;
  return { count: left.length, rms, max_abs: max, mean_abs, baseline_rms, relative_rms: Number.isFinite(relative_rms) ? relative_rms : null };
}

let pendingRun = Promise.resolve();
export function runInputDrift(options) {
  const next = pendingRun.then(() => runInputDriftOnce(options));
  pendingRun = next.catch(() => {});
  return next;
}

async function runInputDriftOnce({ analysis, modelBytes, runtime, sha256Hex, signal, onProgress = () => {}, inputPairs = null, onOutputs = null }) {
  const availability = inputDriftAvailability(analysis, Boolean(modelBytes?.byteLength));
  if (!availability.ready) throw new Error(availability.reason);
  const check = () => signal?.throwIfAborted();
  const dispose = values => { for (const v of Array.isArray(values) ? values : Object.values(values || {})) v?.delete?.(); };
  check(); onProgress("Loading the local WASM runtime…");
  if (analysis.format === 'onnx' && !runtime?.onnx) {
    const {createOnnxDriftRuntime} = await import('./onnx-drift-runtime.js');
    runtime = createOnnxDriftRuntime();
  }
  await runtime.ensure("wasm"); check();
  const { Tensor, loadAndCompile } = await runtime.loadCore();
  let model;
  try {
    onProgress("Preparing this model for two local runs…");
    model = await loadAndCompile(modelBytes, { accelerator: "wasm" }); check();
    const inputs = model.getInputDetails(), outputs = model.getOutputDetails();
    if (inputs.length !== analysis.inputs.length) throw new Error("Runtime and artifact input counts differ.");
    const pairs = inputs.map((details, i) => {
      const declared = analysis.inputs[i];
      if (details.dtype !== declared.dtype.toLowerCase() || !Array.from(details.shape).every((dim,axis)=>dim===declared.shape[axis] || (declared.dimension_bindings||[declared.shape_binding]).some(b=>b?.axis===axis && dim===b.parameter && declared.shape[axis]===b.value)) || details.shape.length!==declared.shape.length) throw new Error("Runtime and recorded input contracts differ; prepare an explicit input binding.");
      return inputPairs ? inputPairs[i] : driftInputPair(declared, i === 0);
    });
    if (!pairs[0].contract.changed_values) throw new Error("The requested input change is fully clipped; no drift observation can be made.");
    const run = async (key, label) => {
      check(); onProgress(label); await new Promise(resolve => setTimeout(resolve, 0)); check();
      const tensors = []; let result;
      try {
        for (const [i, pair] of pairs.entries()) tensors.push(Tensor.fromTypedArray(pair[key], analysis.inputs[i].shape));
        const started = performance.now(); result = await model.run(tensors); const run_ms = performance.now() - started; check();
        const rows = Array.isArray(result) ? result : outputs.map(d => result?.[d.name]);
        if (rows.length !== outputs.length || !rows.length) throw new Error("The runtime output count is incomplete.");
        const values = [];
        for (const [i, tensor] of rows.entries()) {
          if (!tensor) throw new Error("A declared output is missing.");
          const data = await tensor.data();
          if (![Float32Array, Int8Array, Uint8Array, Int32Array].some(Type => data instanceof Type)) throw new Error("This output encoding needs a dedicated numerical observer.");
          const shape = Array.from(tensor.type?.layout?.dimensions || outputs[i].shape);
          if (!shape.length || !shape.every(v => Number.isInteger(v) && v > 0) || shape.reduce((a,b) => a*b,1) !== data.length) throw new Error("Runtime output shape does not match its values.");
          values.push({ data: data.slice(), shape, dtype: outputs[i].dtype });
        }
        return { values, run_ms };
      } finally { dispose(result); dispose(tensors); }
    };
    const baseline = await run("baseline", "Running the baseline input (1 of 2)…");
    const perturbed = await run("changed", "Running the changed input (2 of 2)…");
    const observations = baseline.values.map((before, i) => {
      const after = perturbed.values[i];
      if (before.dtype !== after.dtype || JSON.stringify(before.shape) !== JSON.stringify(after.shape)) throw new Error("Output shape or dtype changed; elementwise drift is not assessable.");
      const recorded = analysis.outputs?.[i];
      const bound = recorded && recorded.dtype?.toLowerCase() === before.dtype && JSON.stringify(recorded.shape) === JSON.stringify(before.shape) && (!recorded.name || recorded.name === outputs[i].name);
      const tensor = bound ? recorded : {dtype: before.dtype};
      const realBefore = outputRealValues(before.data,tensor,before.shape), realAfter = outputRealValues(after.data,tensor,after.shape);
      const real = realBefore && realAfter ? {unit:realBefore.unit,quantization:realBefore.quantization,...outputDriftObservation(realBefore.values,realAfter.values)} : null;
      return { index: i, name: outputs[i].name, dtype: before.dtype, shape: before.shape, unit: before.dtype === "float32" ? "output value" : "stored output code", ...outputDriftObservation(before.data, after.data), ...(before.dtype !== "float32" ? { relative_rms: null } : {}), real,
        real_unavailable: real ? null : 'Complete, matching output quantization metadata is unavailable.',
        top1: real ? outputTop1(realBefore.values,realAfter.values,before.shape) : null };
    });
    const model_sha256 = await sha256Hex(modelBytes); check();
    onOutputs?.({baseline:baseline.values,changed:perturbed.values});
    return { schema: "deepbom.input_drift_observation.v1", protocol: pairs[0].contract.baseline?.range_basis==='input_quantizer_range_intersection'?'deepbom.input_drift.quantizer_range.v2':pairs[0].contract.baseline?.mode==='seeded'?"deepbom.input_drift.seeded_alternating.v1":INPUT_DRIFT_PROTOCOL, status: "complete", generated_at: new Date().toISOString(), model: { filename: analysis.model_name || analysis.filename || "", sha256: model_sha256 }, backend: "wasm", runtime: { package: runtime.onnx ? "onnxruntime-web" : "@litertjs/core", version: runtime.version ?? null, wasm_variant: runtime.mode ?? null, user_agent: globalThis.navigator?.userAgent || null }, input_source: pairs[0].contract.baseline?.mode==='seeded'?"synthetic_seeded_baseline":"synthetic_zero_baseline", inputs: pairs.map(p => p.contract), outputs: observations, timing: { baseline_ms: baseline.run_ms, perturbed_ms: perturbed.run_ms, samples_per_input: 1, interpretation: "Individual run times; not variance or a latency benchmark." }, scope: { executed: ["input_perturbation", "output_drift"], not_executed: ["weight_perturbation", "image_pattern_sweep", "cross_model_comparison", "accuracy_evaluation"] }, interpretation: "Per-output observations under this input protocol. No calibrated risk threshold or release verdict. Raw integer codes and real-valued outputs are separate units.", privacy: "Model bytes, inputs, and outputs stay in this browser." };
  } finally { await model?.delete?.(); }
}

export function inputDriftSummary(result) {
  if (!result?.outputs?.length) return null;
  return result.outputs.map(o => `Output ${o.index + 1}: ${driftOutputText(o)}, ${o.count} values`).join("; ");
}
