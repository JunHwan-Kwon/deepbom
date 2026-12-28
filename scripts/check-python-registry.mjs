// A GitHub wheel release is not a complete PyPI channel. Fail before promoting a pin.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const published = JSON.parse(await readFile('release/published-channels.json', 'utf8'));
const manifest = JSON.parse(await readFile('release/python-wheels.json', 'utf8'));
const version = process.argv.includes('--release') ? manifest.version : published.python;
let response;
for (let attempt = 0; attempt < 3; attempt++) {
  try {
    response = await fetch(`https://pypi.org/pypi/deepbom/${version}/json`, {signal: AbortSignal.timeout(15000)});
    if (!response.ok) throw new Error(`PyPI HTTP ${response.status}`);
    break;
  } catch (error) { if (attempt === 2) throw error; }
}
const data = await response.json();
const expected = manifest.wheels.map(w => ({...w, filename:w.filename.replace(`-${manifest.version}-`, `-${version}-`)}));
const missing = expected.filter(w => !data.urls.some(r => r.filename === w.filename && !r.yanked && r.packagetype === 'bdist_wheel'
  && (version !== manifest.version || r.digests.sha256 === w.sha256 && r.size === w.size)));
assert.equal(missing.length, 0, `PyPI ${version} is incomplete or differs from verified wheels: ${missing.map(w=>w.filename).join(', ')}. Do not promote published-channels.json; GitHub assets are a separate fallback.`);
console.log(`PyPI channel ${version}: all ${expected.length} platform wheels available${version === manifest.version ? ' with verified release hashes' : ''}.`);
