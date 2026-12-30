// Presentation only. Parser results and CLI/MCP diagnostics retain their exact text.
export function artifactFailure(error){
 const diagnostic=error?.message||String(error),text=diagnostic.toLowerCase();
 let message;
 if(/empty (?:model )?file|zero.byte/.test(text))message='This file is empty. Choose a complete model file.';
 else if(/not a recognized tflite|file format mismatch/.test(text))message='The file contents do not match its model format. Choose the original file with the correct extension.';
 else if(/invalid gguf magic|gguf.*(magic|header)/.test(text))message='This file does not start with a valid GGUF header. It may have been renamed or incompletely downloaded.';
 else if(/malformed protobuf|unterminated protobuf|unsupported protobuf wire|protobuf.*(bounds|truncated|invalid)/.test(text))message='The model data could not be read. The file may be damaged, incomplete, or in a different format.';
 else if(/invalid.*(magic|flatbuffer)|truncated|exceeds.*bounds|unexpected end|invalid safetensors/.test(text))message='The file header or data is incomplete or does not match its format. Choose a complete model file.';
 else if(/external data|sidecar|shard.*missing|missing.*shard/.test(text))message='This model needs companion files. Add the required files under More input options, then try again.';
 return {diagnostic,message:message||'Analysis stopped before completing. Try again; if it persists, choose another file or open the technical details.',
  retry:!message||/companion files/.test(message)};
}
export function showArtifactFailure(error){
 const result=artifactFailure(error),details=document.getElementById('artifactErrorDetails');
 details.hidden=false;details.open=false;details.querySelector('pre').textContent=result.diagnostic;
 document.getElementById('analysisPlanStatus').textContent=result.message;
 return result;
}
