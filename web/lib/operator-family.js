// Presentation categories only; these do not assert fused blocks or execution paths.
export const OPERATOR_FAMILIES = Object.freeze({convolution:'Convolution', matrix:'Matrix / dense', elementwise:'Elementwise / activation', reduction:'Pooling / reduction', adapter:'Shape / quantization', other:'Other'});
export function operatorFamily(value) {
 const op=String(value||'').replaceAll('_','').toUpperCase();
 if(/^(CONV[123]D|CONV|CONVTRANSPOSE|DEPTHWISECONV[123]D|DEPTHWISECONV|QLINEARCONV|CONVINTEGER)$/.test(op))return 'convolution';
 if(/^(MATMUL|GEMM|FULLYCONNECTED|BATCHMATMUL|QLINEARMATMUL|MATMULINTEGER)$/.test(op))return 'matrix';
 if(/^(ADD|SUB|MUL|DIV|MAX|MIN|RELU6?|CLIP|SIGMOID|LOGISTIC|TANH|HARDSWISH|LEAKYRELU|PRELU|QLINEARADD|QLINEARMUL)$/.test(op))return 'elementwise';
 if(/POOL|^REDUCE|^MEAN$|^SOFTMAX$/.test(op))return 'reduction';
 if(/^(QUANTIZE(LINEAR)?|DEQUANTIZE(LINEAR)?|CAST|RESHAPE|TRANSPOSE|SQUEEZE|UNSQUEEZE|FLATTEN|EXPAND|IDENTITY|CONCAT(ENATION)?)$/.test(op))return 'adapter';
 return 'other';
}
