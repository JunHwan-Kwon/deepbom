import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import process from "node:process";

const root = process.cwd();
const releaseRoot = path.join(root, ".local-validation", "channel-release");
const packageRoot = path.join(releaseRoot, "npm", "package");
const expectedMembers = [
  "LICENSE",
  "README.md",
  "THIRD_PARTY_NOTICES.md",
  "bin/capture-activation-evidence.py",
  "bin/deepbom-self-test.onnx",
  "bin/deepbom.mjs",
  "package.json",
  "pkg/gguf_lineage.wasm",
  "pkg/release-manifest.json",
  "pkg/tflite_wasm_audit_bg.wasm",
  "sdk/index.d.mts",
  "sdk/index.mjs",
  "skills/deepbom-aibom/LICENSE",
  "skills/deepbom-aibom/NOTICE",
  "skills/deepbom-aibom/SKILL.md",
  "skills/deepbom-aibom/assets/SOURCES.md",
  "skills/deepbom-aibom/references/field-map.md",
  "skills/deepbom-aibom/scripts/manifest.mjs",
  "skills/deepbom/SKILL.md",
  "skills/deepbom/agents/openai.yaml",
  "skills/deepbom/references/capability-selection.md",
  "skills/deepbom/references/evidence-semantics.md",
  "skills/deepbom/references/failure-recovery.md",
  "skills/deepbom/scripts/verify-deepbom.mjs",
];

if (!existsSync(packageRoot)) {
  throw new Error("Public package boundary check requires npm run build:channels first.");
}

const members = (await collectFiles(packageRoot)).map((file) => relative(packageRoot, file)).sort();
assertEqual(members, expectedMembers, "npm package member allowlist");

const packageDocument = JSON.parse(await readFile(path.join(packageRoot, "package.json"), "utf8"));
assert(packageDocument.name === "deepbom", "Unexpected npm package name.");
assert(packageDocument.mcpName === "io.github.JunHwan-Kwon/deepbom", "npm MCP Registry identity drifted.");
assert(packageDocument.license === "Apache-2.0", "Public npm package must use Apache-2.0.");
assert(packageDocument.private !== true, "Generated npm package must not inherit the private monorepo publication guard.");
assert(packageDocument.repository?.url === "git+https://github.com/JunHwan-Kwon/deepbom.git", "npm repository identity drifted.");
assert(packageDocument.homepage === "https://deepbom.org", "npm homepage identity drifted.");
assert(packageDocument.bugs?.url === "https://github.com/JunHwan-Kwon/deepbom/issues", "npm issue-tracker identity drifted.");
assert(packageDocument.publishConfig?.access === "public", "npm package access must be explicit.");
assert(packageDocument.bin?.deepbom === "bin/deepbom.mjs", "npm CLI entry point drifted.");
assert(packageDocument.exports?.["."]?.import === "./sdk/index.mjs", "Public SDK entry point is missing.");
assert(packageDocument.exports?.["."]?.types === "./sdk/index.d.mts", "Public SDK declarations are missing.");
for (const keyword of ["static-analysis", "agent-skills", "model-context-protocol"]) {
  assert(packageDocument.keywords?.includes(keyword), `npm discovery keyword is missing: ${keyword}`);
}

const packagedReadme = await readFile(path.join(packageRoot, "README.md"), "utf8");
const installVersions = [...packagedReadme.matchAll(/deepbom@(\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?)/g)].map(match => match[1]);
assert(installVersions.length > 0, "Package README must include an explicit installation version.");
assert(installVersions.every(version => version === packageDocument.version),
  "Package README installation commands must use the packaged version, not a previously published engine.");

const publicLicense = await readFile(path.join(root, "channels", "LICENSE"));
const packagedLicense = await readFile(path.join(packageRoot, "LICENSE"));
assert(sha256(publicLicense) === sha256(packagedLicense), "Packaged license differs from the public channel license.");
const sourceNotices = await readFile(path.join(root, "THIRD_PARTY_NOTICES.md"));
const packagedNotices = await readFile(path.join(packageRoot, "THIRD_PARTY_NOTICES.md"));
assert(sha256(sourceNotices) === sha256(packagedNotices), "Packaged third-party notices differ from the reviewed source notices.");

const releaseManifest = JSON.parse(await readFile(path.join(packageRoot, "pkg", "release-manifest.json"), "utf8"));
assert(releaseManifest.schema === "deepbom.npm_release.v1", "Unexpected npm release-manifest schema.");
assert(releaseManifest.license?.spdx === "Apache-2.0", "Release manifest is missing the public SPDX license.");
assert(releaseManifest.source?.distribution === "public_channel", "Release manifest is missing its public source-distribution identity.");
assert(Number.isInteger(releaseManifest.public_bundle_input_count) && releaseManifest.public_bundle_input_count > 0,
  "Release manifest is missing the verified public bundle input count.");

const wasm = await readFile(path.join(packageRoot, "pkg", "tflite_wasm_audit_bg.wasm"));
assert(sha256(wasm) === releaseManifest.runtime?.tflite_wasm_sha256, "Packaged WASM digest does not reproduce.");
assertWasmHasNoDebugCustomSections(wasm);
const ggufWasm = await readFile(path.join(packageRoot, "pkg", "gguf_lineage.wasm"));
const ggufBuild = JSON.parse(await readFile(path.join(root, "third_party", "gguf-lineage", "build.json"), "utf8"));
assert(sha256(ggufWasm) === releaseManifest.runtime?.gguf_lineage_wasm_sha256, "Packaged GGUF kernel differs from the release manifest.");
assert(sha256(ggufWasm) === ggufBuild.wasm_sha256, "Packaged GGUF kernel differs from the pinned arithmetic build.");
assertWasmHasNoDebugCustomSections(ggufWasm);

const selfTestRelativePath = releaseManifest.runtime?.self_test?.file;
assert(selfTestRelativePath === "bin/deepbom-self-test.onnx", "Release manifest self-test path drifted.");
const selfTest = await readFile(path.join(packageRoot, selfTestRelativePath));
const selfTestSource = await readFile(path.join(root, "web", "samples", "gpu_partition_probe.onnx"));
assert(sha256(selfTest) === releaseManifest.runtime.self_test.sha256, "Packaged self-test digest does not reproduce.");
assert(sha256(selfTest) === sha256(selfTestSource), "Packaged self-test differs from the hash-pinned public source fixture.");

const collector = await readFile(path.join(packageRoot, "bin", "capture-activation-evidence.py"));
const collectorSource = await readFile(path.join(root, "scripts", "capture-activation-evidence.py"));
assert(sha256(collector) === sha256(collectorSource), "Packaged activation collector differs from its public source.");

const bundle = await readFile(path.join(packageRoot, "bin", "deepbom.mjs"), "utf8");
assert(bundle.includes(releaseManifest.runtime.tflite_wasm_sha256), "Packaged CLI does not bind the declared WASM digest.");
assert(bundle.includes(releaseManifest.runtime.self_test.sha256), "Packaged CLI does not bind the declared self-test digest.");
assert(bundle.includes("deepbom.agent_capabilities.v1"), "Packaged CLI is missing the agent capability contract.");
assert(bundle.includes("deepbom.agent_integration.v1"), "Packaged CLI is missing safe agent integration management.");
assert(bundle.includes("hosted_analysis_endpoint"), "Packaged CLI is missing the no-hosted-analysis boundary.");
const forbiddenText = [
  [/(?:^|[^A-Za-z])(?:[A-Za-z]:\\\\(?:Users|consistency|workspace)|\/home\/runner\/work\/)/, "absolute build path"],
  [/(?:sourceMappingURL|sourcesContent)/, "source-map marker"],
  [/(?:protected\/deepbom_wasm|web\/protected\/deepbom|deepbom_wasm_bg\.wasm)/, "protected analyzer path or payload"],
  [/scripts\/generate-(?:ort-rulepack|tflite-delegate-rulepack|xnnpack-delegate-rulepack)\.mjs/, "private rulepack generator path"],
  [/(?:ORT_EP_RULES|TFLITE_DELEGATE_RULES|fn\s+a55_kernel_candidates)/, "private generated-rule symbol"],
  [/(?:npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)/, "publication credential or private key"],
  [/(?:CycloneDX\s+2\.0|cyclonedx-(?:20-preview|draft-profiles|perspective)|jsonpath-rfc95(?:35))/i, "private standards draft material"],
];
for (const [pattern, label] of forbiddenText) {
  assert(!pattern.test(bundle), `Public JavaScript bundle contains ${label}.`);
}

const forbiddenMemberPatterns = [/\.map$/i, /(?:^|\/)\.env(?:\.|$)/i, /(?:^|\/)\.git(?:\/|$)/i, /(?:^|\/)protected(?:\/|$)/i];
for (const member of members) {
  assert(!forbiddenMemberPatterns.some((pattern) => pattern.test(member)), `Forbidden public package member: ${member}`);
}

console.log(`Public package boundary passed (${members.length} exact members; ${releaseManifest.public_bundle_input_count} bundled source inputs; license, secrets, source maps, protected paths, and WASM custom sections checked).`);

async function collectFiles(directory) {
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...await collectFiles(file));
    else if (entry.isFile()) files.push(file);
  }
  return files;
}

function assertWasmHasNoDebugCustomSections(bytes) {
  assert(bytes.length >= 8 && bytes.subarray(0, 4).equals(Buffer.from([0x00, 0x61, 0x73, 0x6d])), "Packaged WASM magic is invalid.");
  let offset = 8;
  const forbidden = new Set(["name", "producers", "sourceMappingURL", "external_debug_info"]);
  while (offset < bytes.length) {
    const id = bytes[offset];
    offset += 1;
    const sectionSize = readUleb(bytes, offset);
    offset = sectionSize.next;
    const end = offset + sectionSize.value;
    assert(end <= bytes.length, "Packaged WASM section extends beyond the payload.");
    if (id === 0) {
      const nameLength = readUleb(bytes, offset);
      const nameStart = nameLength.next;
      const nameEnd = nameStart + nameLength.value;
      assert(nameEnd <= end, "Packaged WASM custom-section name is truncated.");
      const name = bytes.subarray(nameStart, nameEnd).toString("utf8");
      assert(!forbidden.has(name) && !name.startsWith(".debug_"), `Packaged WASM exposes debug custom section ${name}.`);
    }
    offset = end;
  }
  assert(offset === bytes.length, "Packaged WASM section ledger did not conserve byte length.");
}

function readUleb(bytes, start) {
  let value = 0;
  let shift = 0;
  let offset = start;
  for (let index = 0; index < 5; index += 1) {
    assert(offset < bytes.length, "Truncated WASM ULEB128 value.");
    const byte = bytes[offset];
    offset += 1;
    value |= (byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) return { value: value >>> 0, next: offset };
    shift += 7;
  }
  throw new Error("Oversized WASM ULEB128 value.");
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function relative(base, file) {
  return path.relative(base, file).replaceAll(path.sep, "/");
}

function assertEqual(actual, expected, label) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `${label} mismatch:\nexpected ${JSON.stringify(expected)}\nobserved ${JSON.stringify(actual)}`);
}

function assert(condition, message) {
  if (!condition) throw new Error(message);
}
