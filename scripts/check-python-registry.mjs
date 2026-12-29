// A GitHub wheel release is not a complete PyPI channel. Fail before promoting a pin.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
const published = JSON.parse(await readFile('release/published-channels.json', 'utf8'));
const manifest = JSON.parse(await readFile('release/python-wheels.json', 'utf8'));
const version = process.argv.includes('--release') ? manifest.version : published.python;
async function registry(project, version) {
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const response = await fetch(`https://pypi.org/pypi/${project}/${version}/json`, {signal: AbortSignal.timeout(15000)});
      if (!response.ok) throw new Error(`PyPI HTTP ${response.status}`);
      return await response.json();
    } catch (error) { if (attempt === 2) throw error; }
  }
}
const data = await registry('deepbom', version);
const available = data.urls.filter(r => !r.yanked && r.packagetype === 'bdist_wheel');
if (version === manifest.version) {
  const missing = manifest.wheels.filter(w => !available.some(r => r.filename === w.filename && r.digests.sha256 === w.sha256 && r.size === w.size));
  assert.equal(missing.length, 0, `PyPI ${version} differs from verified wheels: ${missing.map(w=>w.filename).join(', ')}. Do not promote published-channels.json.`);
  const runtime = manifest.runtime_dependency;
  if (runtime) {
    assert((data.info.requires_dist ?? []).includes(`${runtime.distribution}==${runtime.version}`), 'PyPI must declare the automatic runtime dependency');
    const records = (await registry(runtime.distribution, runtime.version)).urls;
    for (const w of runtime.wheels) assert(records.some(r => !r.yanked && r.filename === w.filename && r.size === w.size && r.digests.sha256 === w.sha256), `Runtime wheel unavailable or changed: ${w.filename}`);
  }
} else {
  // While preparing a new release, availability checks still describe the
  // published pin. Both legacy embedded runtimes and common wheels are valid.
  if (available.some(r => r.filename.endsWith('-py3-none-any.whl'))) {
    const dependency = (data.info.requires_dist ?? []).find(r => /^nodejs-wheel-binaries==[0-9]+\.[0-9]+\.[0-9]+$/.test(r));
    assert(dependency, 'A common wheel must declare its exact runtime dependency');
    const records = (await registry('nodejs-wheel-binaries', dependency.split('==')[1])).urls.filter(r => !r.yanked);
    for (const suffix of ['manylinux_2_28_x86_64', 'manylinux_2_28_aarch64', 'macosx_13_0_x86_64', 'macosx_13_0_arm64', 'win_amd64', 'win_arm64'])
      assert(records.some(r => r.filename.endsWith(`-${suffix}.whl`)), `Runtime ${dependency} is incomplete: missing ${suffix}`);
  } else {
    for (const suffix of ['manylinux_2_28_x86_64', 'manylinux_2_28_aarch64', 'macosx_14_0_x86_64', 'macosx_14_0_arm64', 'win_amd64', 'win_arm64'])
      assert(available.some(r => r.filename.endsWith(`-${suffix}.whl`)), `PyPI ${version} is incomplete: missing ${suffix}`);
  }
}
console.log(`PyPI channel ${version}: ${available.length} wheel${available.length === 1 ? "" : "s"} available${version === manifest.version ? ' with verified release hashes and dependencies' : ''}.`);
