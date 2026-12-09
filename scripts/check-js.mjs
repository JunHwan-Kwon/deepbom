import { availableParallelism } from "node:os";
import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { collectFileSizes } from "./size-utils.mjs";

const requiredRoots = ["web", "scripts"];
for (const root of requiredRoots) {
  if (!existsSync(root)) throw new Error(`Required JavaScript source root is missing: ${root}`);
}
const roots = [
  "web",
  "worker",
  "scripts",
].filter((root) => existsSync(root));
const deadFunctionGuardFiles = [
  "web/app.js",
  "web/admin.js",
  "worker/index.js",
].filter((file) => existsSync(file));

const files = (await Promise.all(roots.map((root) => collectFileSizes(root, {
  relativeRoot: ".",
  extensions: new Set([".js", ".mjs"]),
  ignoredDirs: new Set(["node_modules", "vendor"]),
}))))
  .flat()
  .map((file) => file.path)
  .sort();

// Each syntax check has its own Node parser; bounded workers avoid serial
// process-startup cost without executing source or sharing mutable state.
let nextFile=0;
const failures=[];
await Promise.all(Array.from({length:Math.min(4,availableParallelism())},async()=>{
  while(nextFile<files.length){
    const file=files[nextFile++];
    const result=await new Promise(resolve=>{
      const child=spawn(process.execPath,["--check",file],{stdio:["ignore","pipe","pipe"]});
      let output="";child.stdout.on("data",chunk=>output+=chunk);child.stderr.on("data",chunk=>output+=chunk);
      child.on("error",error=>resolve({code:-1,output:String(error)}));
      child.on("close",code=>resolve({code,output}));
    });
    if(result.code!==0)failures.push({file,...result});
  }
}));
if(failures.length){
  failures.sort((a,b)=>a.file.localeCompare(b.file));
  for(const failure of failures)process.stderr.write(`${failure.file}: ${failure.output}\n`);
  throw new Error(`Syntax check failed for ${failures.length} file(s).`);
}

const deadFunctions = deadFunctionGuardFiles.flatMap((file) =>
  unusedFunctionDeclarations(file).map((name) => `${file}:${name}`),
);
if (deadFunctions.length) {
  throw new Error(`Unused function declarations: ${deadFunctions.join(", ")}`);
}

console.log(`JavaScript syntax check passed (${files.length} files, dead-function guard enabled for ${deadFunctionGuardFiles.length} entry modules).`);

function unusedFunctionDeclarations(file) {
  const source = readFileSync(file, "utf8");
  const names = [...source.matchAll(/^(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(/gm)]
    .map((match) => match[1]);
  return [...new Set(names)].filter((name) => {
    const count = [...source.matchAll(new RegExp(`\\b${escapeRegExp(name)}\\b`, "g"))].length;
    return count <= 1;
  });
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
