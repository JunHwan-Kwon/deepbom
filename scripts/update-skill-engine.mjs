// Refresh only from the published npm pin; review the new digest before committing.
import {readFile, writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
const {npm:version} = JSON.parse(await readFile('release/published-channels.json', 'utf8'));
const get = async url => { const r = await fetch(url, {signal:AbortSignal.timeout(60000)}); if(!r.ok) throw new Error(`HTTP ${r.status}: ${url}`); return r; };
const metadata = await (await get(`https://registry.npmjs.org/deepbom/${version}`)).json();
const url = `https://registry.npmjs.org/deepbom/-/deepbom-${version}.tgz`;
if (metadata.name !== 'deepbom' || metadata.version !== version || metadata.dist.tarball !== url || metadata.dependencies && Object.keys(metadata.dependencies).length) throw new Error('Unexpected npm identity or dependencies');
const bytes = Buffer.from(await (await get(url)).arrayBuffer());
const integrity = 'sha512-'+createHash('sha512').update(bytes).digest('base64');
if (metadata.dist.integrity !== integrity || metadata.dist.unpackedSize > 30*1024*1024) throw new Error('npm integrity/size verification failed');
const root = 'skills/deepbom-model-evidence/';
await writeFile(root+'vendor/deepbom.tgz', bytes);
await writeFile(root+'engine.json', JSON.stringify({name:'deepbom',version,archive:'vendor/deepbom.tgz',url,integrity,size:bytes.length,unpacked_size:metadata.dist.unpackedSize,node_minimum:20},null,2)+'\n');
console.log(`Pinned published engine ${version}; run the offline Skill and archive tests before committing.`);
