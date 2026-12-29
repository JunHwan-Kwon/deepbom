import {readFile} from 'node:fs/promises';
const lock=JSON.parse(await readFile('config/python-runtime.v1.json'));
async function json(url){const r=await fetch(url,{signal:AbortSignal.timeout(30000)});if(!r.ok)throw Error(`${url}: ${r.status}`);return r.json();}
const [python,node]=await Promise.all([json('https://pypi.org/pypi/nodejs-wheel-binaries/json'),json('https://nodejs.org/dist/index.json')]);
const major=lock.node_version.split('.')[0],latest=node.find(r=>r.version.startsWith('v'+major+'.'));
console.log(`Pinned runtime: ${lock.version}; PyPI runtime: ${python.info.version}; Node ${major} upstream: ${latest?.version}; security release: ${Boolean(latest?.security)}`);
if(python.info.version!==lock.version||latest?.version!=='v'+lock.node_version){
 console.error('Review runtime updates with scripts/update-python-runtime.py and the six-platform release matrix. Upstream/package lag requires maintainer review; do not bypass integrity pins.');process.exitCode=1;
}

const workflow=await readFile('.github/workflows/release-channels.yml','utf8');
const versions=new Set(workflow.split('\n').filter(line=>line.includes('node-version:')).flatMap(line=>line.match(/\d+[.]\d+[.]\d+/g)||[]));
for(const version of versions){const current=node.find(r=>r.version.startsWith('v'+version.split('.')[0]+'.'));console.log(`CI runtime ${version}: upstream ${current?.version}`);if(current?.version!=='v'+version)process.exitCode=1;}
