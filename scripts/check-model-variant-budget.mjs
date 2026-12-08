import assert from 'node:assert/strict';
import {readdir,stat} from 'node:fs/promises';
const root='evidence/models/variants/2026-12-08-full-analysis';
async function walk(p){const rows=[];for(const e of await readdir(p,{withFileTypes:true})){const name=p+'/'+e.name;if(e.isDirectory())rows.push(...await walk(name));else{assert(e.isFile(),'Only regular generated files are allowed');rows.push({path:name,bytes:(await stat(name)).size});}}return rows;}
const rows=await walk(root),total=rows.reduce((n,r)=>n+r.bytes,0),largest=Math.max(...rows.map(r=>r.bytes));
assert(total<=660*1024**2,'Generated BOM collection exceeds its 660 MiB source archive budget');
assert(largest<=48*1024**2,'A generated BOM exceeds its 48 MiB GitHub download budget');
console.log(`Generated model BOMs: ${(total/1024**2).toFixed(2)} / 660 MiB total, ${(largest/1024**2).toFixed(2)} / 48 MiB largest file; not bundled into the hosted site`);
