// Use the same selection event for fetched examples and dropped local files.
export function setFilePickerFiles(input,files){
 const selection=new DataTransfer();for(const file of files)selection.items.add(file);
 input.files=selection.files;input.dispatchEvent(new Event('change',{bubbles:true}));
}
// Shared local file selection: native keyboard/chooser behavior, themed drop surface.
export function mountFilePickers({root=document,onError=()=>{}}={}){
 for(const input of root.querySelectorAll('.comparison-file-picker input[type=file]')){
  if(input.dataset.pickerMounted)continue;input.dataset.pickerMounted='true';
  const picker=input.closest('.comparison-file-picker'),caption=picker.querySelector('[data-file-name]'),empty=caption.textContent;
  input.addEventListener('change',()=>{caption.textContent=[...input.files].map(f=>f.name).join(', ')||empty;});
  picker.addEventListener('dragover',e=>{e.preventDefault();if(!input.disabled)picker.dataset.dragging='true';});
  picker.addEventListener('dragleave',()=>{delete picker.dataset.dragging;});
  picker.addEventListener('drop',e=>{e.preventDefault();delete picker.dataset.dragging;if(input.disabled)return;const files=[...e.dataTransfer.files];if(!files.length)return;if(!input.multiple&&files.length!==1){onError('Choose one file in this field.');return;}setFilePickerFiles(input,files);});
 }
}
