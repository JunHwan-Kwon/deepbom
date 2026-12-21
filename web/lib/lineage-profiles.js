import {GGUF_METHODS,ggufMethod,ggufProfile} from './gguf-lineage.js';
import {FP8_METHODS,fp8Method,fp8Profile} from './fp8-lineage.js';
import {canonicalJson} from './report-utils.js';
import {sha256TextHex} from './sha256-sync.js';

const definitions = {
  inc_v1_9_symmetric_128: {label:'INC 1.9 — symmetric range 128',format:'onnx',range:128},
  inc_v1_9_symmetric_254: {label:'INC 1.9 — symmetric range 254',format:'onnx',range:254},
};
export const PRODUCER_METHODS = Object.freeze(Object.keys(definitions));
export const LINEAGE_METHODS = Object.freeze(['nearest_even','nearest_even_fp32','symmetric_int8_range',...PRODUCER_METHODS,...FP8_METHODS,...GGUF_METHODS,'qat','adaround','unspecified','fine_tune','distillation']);
export const producerMethod = method => Object.hasOwn(definitions,method);
export function lineageProfile(method) {
  if(ggufMethod(method)){const p={id:method,version:'1',format:'gguf',...ggufProfile(method)};return {...p,sha256:sha256TextHex(canonicalJson(p))};}
  if(fp8Method(method)){const p={id:method,version:'1',format:'safetensors',...fp8Profile(method)};return {...p,sha256:sha256TextHex(canonicalJson(p))};}
  if (!producerMethod(method)) return null;
  const d=definitions[method];
  const profile={id:method,version:'1',format:d.format,quantize_range:d.range,
    source:{repository:'https://github.com/intel/neural-compressor',revision:'768c49e249c61b9f1287f113996b033ee17d9fd9',path:'neural_compressor/adaptor/ox_utils/util.py'},
    weights:'binary64 max(abs(FP32 reference)) * 2 / quantize_range; binary64 division; nearest-even; signed int8 cast',
    bias:'binary32 scale product and division; nearest-even; explicit invalid INT32 conversion result -2147483648',
    folding:'binary32 intermediates; no fused multiply-add',
    boundary:'Reproduction of this explicit source-matched procedure, not identification of the historical producer. INT32 invalid conversions are recorded separately.'};
  return {...profile,sha256:sha256TextHex(canonicalJson(profile))};
}
export function methodLabel(method){return definitions[method]?.label||({nearest_even:'Nearest-even affine / FP16 conversion',nearest_even_fp32:'Explicit FP32 arithmetic, nearest-even conversion',symmetric_int8_range:'Symmetric INT8 reference-range scale before serialization',qat:'QAT observations',adaround:'AdaRound observations',fine_tune:'Fine-tuning observations',distillation:'Distillation observations',unspecified:'Unspecified conversion procedure',gguf_scalar_reference:'GGUF scalar reference encoder (no FMA)',gguf_scalar_production:'GGUF scalar production encoder (optional importance matrix)',fp8_e4m3fn_channel_fp32_divide:'FP8 E4M3FN · channel scale · FP32 division',fp8_e4m3fn_channel_bf16_divide:'FP8 E4M3FN · channel scale · BF16 division',fp8_e4m3fn_channel_fp32_reciprocal:'FP8 E4M3FN · channel scale · FP32 reciprocal',fp8_e4m3fn_channel_bf16_reciprocal:'FP8 E4M3FN · channel scale · BF16 reciprocal',fp8_e4m3fn_block128_reciprocal:'FP8 E4M3FN · 128×128 block scale'})[method]||method;}
