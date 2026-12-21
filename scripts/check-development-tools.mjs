import assert from "node:assert/strict";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { createStaticTestServer } from "./static-test-server.mjs";
import { performance } from "node:perf_hooks";
import { runCommand } from "./run-utils.mjs";
import { isCanonicalSourcePath, isPrivateSourcePath } from "./public-source-policy.mjs";
import { packageCommandIssues, validatePublicMembers, publicCheckTimeout, PUBLIC_SMOKE_CHECKS, PUBLIC_CHECKS, PUBLIC_PACKAGE_OVERRIDES } from "./public-development.mjs";

for (const name of ["web/lib/model-ir.js", "docs/read me.md", ".github/workflows/public-quality.yml"]) {
  assert(isCanonicalSourcePath(name));
}
for (const name of ["../secret", "a/../secret", "/tmp/a", "C:/a", "a\\b", "a//b", "a/./b", "a\0b", ""]) {
  assert(!isCanonicalSourcePath(name), name);
  assert.throws(() => validatePublicMembers([name]), /Not a public source member/);
}
for (const name of ["worker/index.js", "protected/source.rs", "web/protected/a.js", "docs/private/a.md", "scripts/generate-ort-rulepack.mjs"]) {
  assert(isPrivateSourcePath(name), name);
  assert.throws(() => validatePublicMembers([name]), /Not a public source member/);
}
assert.doesNotThrow(() => validatePublicMembers(["README.md", "LICENSE", "scripts/new-check.mjs"]));
const files = ["scripts/test.mjs", "bin/cli.mjs"];
assert.deepEqual(packageCommandIssues({scripts:{test:"node scripts/test.mjs",check:"npm run test"}}, files), []);
assert.deepEqual(packageCommandIssues({scripts:{test:"node scripts/missing.mjs && npm run absent"}}, files),
  ["test references missing scripts/missing.mjs", "test references missing npm script absent"]);
assert.equal(PUBLIC_PACKAGE_OVERRIDES.test, PUBLIC_PACKAGE_OVERRIDES.check);
assert(PUBLIC_SMOKE_CHECKS.length > 0 && PUBLIC_SMOKE_CHECKS.length < PUBLIC_CHECKS.length);
assert(PUBLIC_SMOKE_CHECKS.every(check => PUBLIC_CHECKS.includes(check)));
assert.equal(publicCheckTimeout("scripts/check-cli.mjs"), 600000);
assert.equal(publicCheckTimeout("scripts/check-sdk.mjs"), 300000);
assert.equal(publicCheckTimeout("scripts/check-cli.mjs", "1500"), 1500);
for (const value of ["", "0", "-1", "Infinity", "invalid", "2147483648"]) {
  assert.throws(() => publicCheckTimeout("scripts/check-sdk.mjs", value), /positive bounded integer/);
}
assert.equal(new Set(PUBLIC_CHECKS.map(row => row.join(" "))).size, PUBLIC_CHECKS.length);
assert(PUBLIC_CHECKS.some(([file]) => file === "scripts/check-sdk.mjs"));
assert(PUBLIC_CHECKS.some(([file]) => file === "scripts/check-mcp-server.mjs"));

await runCommand(process.execPath, ["-e", "process.exit(0)"], {timeoutMs:2000});
await assert.rejects(runCommand(process.execPath, ["-e", "process.exit(7)"]), /exit code 7/);
await assert.rejects(runCommand("deepbom-nonexistent-test-command", [], {timeoutMs:2000}), /ENOENT/);
for (const value of [-1, NaN, Infinity, 2147483648]) {
  await assert.rejects(runCommand(process.execPath, [], {timeoutMs:value}), /timeoutMs must be an integer/);
}
const start = performance.now();
await assert.rejects(runCommand(process.execPath,
  ["-e", "process.on('SIGTERM',()=>{});setInterval(()=>{},1000)"],
  {timeoutMs:400,killAfterMs:100}), /exceeded 400 ms/);
assert(performance.now()-start < 5000, "Unresponsive child must terminate");
const directory = await mkdtemp(path.join(tmpdir(), "deepbom-preview-"));
const server = createStaticTestServer(directory, { directoryIndexes: true });
try {
  await mkdir(path.join(directory, "models"));
  await writeFile(path.join(directory, "index.html"), "<title>Preview</title>");
  await writeFile(path.join(directory, "models", "index.html"), "<title>Models</title>");
  await writeFile(path.join(directory, "styles.css"), "body{}");
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const base = "http://127.0.0.1:" + server.address().port;
  assert.equal(await (await fetch(base + "/")).text(), "<title>Preview</title>");
  assert.equal(await (await fetch(base + "/models/?q=a")).text(), "<title>Models</title>");
  assert.equal((await fetch(base + "/styles.css")).headers.get("content-type"), "text/css; charset=utf-8");
  assert.equal(await (await fetch(base + "/", {method:"HEAD"})).text(), "");
  assert.equal((await fetch(base + "/missing/")).status, 404);
  assert.equal((await fetch(base + "/", {method:"POST"})).status, 405);
  assert.equal((await fetch(base + "/%2e%2e%2fsecret")).status, 403);
} finally {
  server.closeAllConnections();
  await new Promise(resolve => server.close(resolve));
  await rm(directory, {recursive:true,force:true});
}
console.log("Development checks passed: source boundary, runner, preview.");
