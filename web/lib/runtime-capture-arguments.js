// Delimiters are parsed from the ends so native tensor names remain unchanged.
export function parseCaptureInput(value) {
  const match = String(value).match(/^(\d+):([\s\S]+):(\d+(?:x\d+)*)$/);
  if (!match) throw new Error("--input requires tensor-index:name:dimxdim...");
  const tensor_index = Number(match[1]);
  const shape = dimensions(match[3], "x");
  if (!Number.isSafeInteger(tensor_index) || tensor_index < 0 || match[2].includes("\0")) throw new Error("Invalid capture input identity.");
  return { tensor_index, name: match[2], shape };
}

export function parseCaptureShape(value) {
  const match = String(value).match(/^([\s\S]+)=(\d+(?:,\d+)*)$/);
  if (!match || match[1].includes("\0")) throw new Error("--shape requires input_name=d0,d1,...");
  return { name: match[1], shape: dimensions(match[2], ",") };
}

function dimensions(value, separator) {
  const shape = value.split(separator).map(Number);
  if (!shape.every(d => Number.isSafeInteger(d) && d > 0)) throw new Error("Capture dimensions must be positive safe integers.");
  return shape;
}
