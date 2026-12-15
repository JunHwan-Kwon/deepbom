import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const expected=JSON.parse(readFileSync('third_party/gguf-lineage/vectors.json'));
const bytes=readFileSync('pkg/gguf_lineage.wasm'),hash=x=>createHash('sha256').update(x).digest('hex');
assert.equal(hash(bytes),expected.wasm_sha256);
const denied=()=>8,{instance}=await WebAssembly.instantiate(bytes,{wasi_snapshot_preview1:{fd_close:denied,fd_fdstat_get:denied,fd_seek:denied,fd_write:denied}}),e=instance.exports;e._initialize();
const x=Float32Array.from({length:1024},(_,i)=>i%17===0?0:(i%127-63)/64+(i%11)/32768),w=Float32Array.from({length:256},(_,i)=>1+(i%7)/8),input=Buffer.concat([Buffer.from(x.buffer),Buffer.from(w.buffer)]);
assert.equal(hash(input),expected.input_sha256);
const xp=e.malloc(x.byteLength),wp=e.malloc(w.byteLength),out=e.malloc(8192);new Float32Array(e.memory.buffer,xp,1024).set(x);new Float32Array(e.memory.buffer,wp,256).set(w);
const cases=expected.comparisons.filter(c=>process.argv.includes('--all-encoders')||c.type<=14||c.type===20);
for(const c of cases){const n=e.encode(c.type,xp,out,4,256,wp,c.entrypoint==='reference'?1:0);assert.equal(n,c.bytes);assert.equal(hash(new Uint8Array(e.memory.buffer,out,n)),c.sha256,`${c.type}/${c.entrypoint}`);}
console.log(`GGUF encoder vectors passed: ${cases.length} pinned native-C outputs agree byte for byte.`);
