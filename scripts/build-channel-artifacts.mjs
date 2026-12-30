import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { access, chmod, copyFile, cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { resolveNpmCommand } from "./run-utils.mjs";
import { writeBuildMetadata } from "./write-build-metadata.mjs";
import { readVersionContract } from "./version-contract.mjs";
import { RELEASE_GENERATED_TRACKED_ARTIFACTS } from "./release-generated-artifacts.mjs";
import { buildMcpbBundle } from "./build-mcpb-bundle.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const packageDocument = JSON.parse(await readFile(path.join(root, "package.json"), "utf8"));
const versionContract = await readVersionContract(root);
const output = resolveOutput(process.argv.slice(2));
const withDist = process.argv.includes("--with-dist");
const publicLicense = path.join(root, "channels", "LICENSE");
const wasmSource = withDist
  ? path.join(root, "dist", "pkg", "tflite_wasm_audit_bg.wasm")
  : path.join(root, "pkg", "tflite_wasm_audit_bg.wasm");
const gitCommit = runCapture("git", ["rev-parse", "HEAD"]).trim();
const gitState = runCapture("git", ["status", "--porcelain=v1", "--untracked-files=all", "--", ".", ":!.local-validation", ":!dist", ":!web/lib/build-metadata.js", ...RELEASE_GENERATED_TRACKED_ARTIFACTS.map((file) => `:!${file}`)]).trim() ? "dirty" : "clean";
const wasmSha256 = createHash("sha256").update(await readFile(wasmSource)).digest("hex");
const selfTestSource = path.join(root, "web", "samples", "gpu_partition_probe.onnx");
const selfTestSha256 = createHash("sha256").update(await readFile(selfTestSource)).digest("hex");
const buildMetadataPath = path.join(root, "web", "lib", "build-metadata.js");
const priorBuildMetadata = existsSync(buildMetadataPath) ? readFileSync(buildMetadataPath) : null;
let buildMetadataRestored = false;
const restoreBuildMetadata = () => {
  if (buildMetadataRestored) return;
  if (priorBuildMetadata) writeFileSync(buildMetadataPath, priorBuildMetadata);
  else rmSync(buildMetadataPath, { force: true });
  buildMetadataRestored = true;
};
process.on("exit", restoreBuildMetadata);
writeBuildMetadata({ publicDistribution: true, bundleContentOverrides: withDist ? new Map([["pkg/tflite_wasm_audit_bg.wasm", readFileSync(wasmSource)]]) : new Map() });
await assertChannelVersions(versionContract);
assertLocalOutput(output);
await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });

const npmRoot = path.join(output, "npm", "package");
await mkdir(path.join(npmRoot, "bin"), { recursive: true });
await mkdir(path.join(npmRoot, "pkg"), { recursive: true });
await mkdir(path.join(npmRoot, "skills", "deepbom"), { recursive: true });
const npmBuildResult = await build({
  entryPoints: [path.join(root, "bin", "deepbom.mjs")],
  outfile: path.join(npmRoot, "bin", "deepbom.mjs"),
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node20",
  minify: true,
  sourcemap: false,
  legalComments: "none",
  metafile: true,
  define: {
    __DEEPBOM_RELEASE_VERSION__: JSON.stringify(packageDocument.version),
    __DEEPBOM_TFLITE_WASM_SHA256__: JSON.stringify(wasmSha256),
    __DEEPBOM_SELF_TEST_SHA256__: JSON.stringify(selfTestSha256),
  },
});
assertPublicBundleInputs(npmBuildResult.metafile, "npm");
await copyFile(wasmSource, path.join(npmRoot, "pkg", "tflite_wasm_audit_bg.wasm"));
await copyFile(path.join(root,"pkg","gguf_lineage.wasm"),path.join(npmRoot,"pkg","gguf_lineage.wasm"));
await copyFile(selfTestSource, path.join(npmRoot, "bin", "deepbom-self-test.onnx"));
await copyFile(path.join(root, "scripts", "capture-activation-evidence.py"), path.join(npmRoot, "bin", "capture-activation-evidence.py"));
await copyFile(path.join(root, "channels", "npm", "README.md"), path.join(npmRoot, "README.md"));
await copyFile(publicLicense, path.join(npmRoot, "LICENSE"));
await copyFile(path.join(root, "THIRD_PARTY_NOTICES.md"), path.join(npmRoot, "THIRD_PARTY_NOTICES.md"));
await cp(path.join(root, "skills", "deepbom"), path.join(npmRoot, "skills", "deepbom"), { recursive: true });
await cp(path.join(root, "skills", "deepbom-aibom"), path.join(npmRoot, "skills", "deepbom-aibom"), { recursive: true });
await mkdir(path.join(npmRoot, "sdk"));
await copyFile(path.join(root,"sdk","index.d.mts"),path.join(npmRoot,"sdk","index.d.mts"));
const sdkBuildResult=await build({entryPoints:[path.join(root,"sdk","index.mjs")],outfile:path.join(npmRoot,"sdk","index.mjs"),bundle:true,platform:"node",format:"esm",target:"node20",minify:true,metafile:true,legalComments:"none"});
assertPublicBundleInputs(sdkBuildResult.metafile,"npm SDK");
await writeFile(path.join(npmRoot, "package.json"), `${JSON.stringify({
  name: "deepbom",
  version: packageDocument.version,
  mcpName: packageDocument.mcpName,
  description: "Local multi-format deployment-artifact analysis for on-device AI models",
  type: "module",
  main: "./sdk/index.mjs",
  types: "./sdk/index.d.mts",
  exports: { ".": { types: "./sdk/index.d.mts", import: "./sdk/index.mjs" }, "./package.json": "./package.json" },
  bin: { deepbom: "bin/deepbom.mjs" },
  files: ["bin/", "pkg/", "sdk/", "skills/deepbom/", "skills/deepbom-aibom/", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"],
  engines: { node: ">=20" },
  license: "Apache-2.0",
  homepage: "https://deepbom.org",
  repository: { type: "git", url: "git+https://github.com/JunHwan-Kwon/deepbom.git" },
  bugs: { url: "https://github.com/JunHwan-Kwon/deepbom/issues" },
  author: "Jun-Hwan Kwon",
  publishConfig: { access: "public" },
  keywords: ["tflite", "onnx", "gguf", "safetensors", "coreml", "executorch", "tensorrt", "quantization", "on-device", "ml-bom", "cyclonedx", "sarif", "static-analysis", "agent-skills", "model-context-protocol", "mcp", "chatgpt"],
}, null, 2)}\n`);
await writeFile(path.join(npmRoot, "pkg", "release-manifest.json"), `${JSON.stringify({
  schema: "deepbom.npm_release.v1",
  version: packageDocument.version,
  source: { git_commit: gitCommit, git_state: gitState, distribution: "public_channel" },
  runtime: {
    node: ">=20",
    tflite_wasm_sha256: wasmSha256,
    gguf_lineage_wasm_sha256: createHash("sha256").update(await readFile(path.join(root,"pkg","gguf_lineage.wasm"))).digest("hex"),
    self_test: { file: "bin/deepbom-self-test.onnx", sha256: selfTestSha256 },
  },
  license: { spdx: "Apache-2.0", file: "LICENSE" },
  public_bundle_input_count: Object.keys(npmBuildResult.metafile.inputs).length,
  supported_inputs: ["tflite", "onnx", "onnx_external_data", "gguf", "safetensors", "safetensors_sharded_repository", "coreml_mlmodel", "coreml_mlpackage", "executorch_pte", "executorch_ptd", "tensorrt_evidence", "tensorrt_llm_contract"],
}, null, 2)}\n`);
const npmPack = resolveNpmCommand(["pack", npmRoot, "--pack-destination", path.join(output, "npm")]);
run(npmPack.command, npmPack.args);
const mcpb = await buildMcpbBundle({
  npmPackageRoot: npmRoot,
  outputRoot: path.join(output, "mcpb"),
  version: packageDocument.version,
});

const engineRoot = path.join(output, "engine", `${process.platform}-${process.arch}`);
await mkdir(path.join(engineRoot, "pkg"), { recursive: true });
await copyFile(publicLicense, path.join(engineRoot, "LICENSE"));
await copyFile(path.join(root, "THIRD_PARTY_NOTICES.md"), path.join(engineRoot, "THIRD_PARTY_NOTICES.md"));
const cjsBundle = path.join(engineRoot, "deepbom.cjs");
const engineBuildResult = await build({
  entryPoints: [path.join(root, "bin", "deepbom.mjs")],
  outfile: cjsBundle,
  bundle: true,
  platform: "node",
  format: "cjs",
  // SEA exposes the executable as __filename. Use its real, platform-correct URL.
  banner: { js: 'const __deepbomModuleUrl = require("node:url").pathToFileURL(__filename).href;' },
  target: `node${process.versions.node.split(".")[0]}`,
  minify: true,
  sourcemap: false,
  legalComments: "none",
  metafile: true,
  define: {
    __DEEPBOM_RELEASE_VERSION__: JSON.stringify(packageDocument.version),
    __DEEPBOM_TFLITE_WASM_SHA256__: JSON.stringify(wasmSha256),
    __DEEPBOM_SELF_TEST_SHA256__: JSON.stringify(selfTestSha256),
    "import.meta.url": "__deepbomModuleUrl",
  },
});
assertPublicBundleInputs(engineBuildResult.metafile, "standalone engine");
restoreBuildMetadata();
await copyFile(wasmSource, path.join(engineRoot, "pkg", "tflite_wasm_audit_bg.wasm"));
await copyFile(path.join(root,"pkg","gguf_lineage.wasm"),path.join(engineRoot,"pkg","gguf_lineage.wasm"));
const engineSelfTestPath = path.join(engineRoot, "deepbom-self-test.onnx");
await copyFile(selfTestSource, engineSelfTestPath);

const executableName = process.platform === "win32" ? "deepbom-core.exe" : "deepbom-core";
const executable = path.join(engineRoot, executableName);
const blob = path.join(engineRoot, "deepbom.blob");
const seaConfig = path.join(engineRoot, "sea-config.json");
await writeFile(seaConfig, `${JSON.stringify({
  main: cjsBundle,
  output: blob,
  disableExperimentalSEAWarning: true,
  useSnapshot: false,
  useCodeCache: false,
}, null, 2)}\n`);
run(process.execPath, ["--experimental-sea-config", seaConfig]);
await copyFile(process.execPath, executable);
if (process.platform !== "win32") await chmod(executable, 0o755);
if (process.platform === "win32") run(await resolveWindowsSignTool(), ["remove", "/s", executable]);
if (process.platform === "darwin") run("codesign", ["--remove-signature", executable]);
const postjectArguments = [
  path.join(root, "node_modules", "postject", "dist", "cli.js"),
  executable,
  "NODE_SEA_BLOB",
  blob,
  "--sentinel-fuse",
  "NODE_SEA_FUSE_fce680ab2cc467b6e072b8b5df1996b2",
  "--overwrite",
];
if (process.platform === "darwin") postjectArguments.push("--macho-segment-name", "NODE_SEA");
run(process.execPath, postjectArguments);
if (process.platform === "darwin") run("codesign", ["--force", "--sign", "-", executable]);
run(executable, ["--version"]);

const engineManifest = {
  schema: "deepbom.packaged_engine.v1",
  version: packageDocument.version,
  version_contract: {
    base_version: versionContract.baseVersion,
    channel: versionContract.channel,
    display_version: versionContract.displayVersion,
    npm_version: versionContract.npmVersion,
    python_version: versionContract.pythonVersion,
    cargo_version: versionContract.cargoVersion,
  },
  platform: process.platform,
  arch: process.arch,
  executable: { filename: executableName, ...(await fileRecord(engineRoot, executable)) },
  license: await fileRecord(engineRoot, path.join(engineRoot, "LICENSE")),
  notices: await fileRecord(engineRoot, path.join(engineRoot, "THIRD_PARTY_NOTICES.md")),
  gguf_lineage_wasm: await fileRecord(engineRoot,path.join(engineRoot,"pkg","gguf_lineage.wasm")),
  tflite_wasm: await fileRecord(engineRoot, path.join(engineRoot, "pkg", "tflite_wasm_audit_bg.wasm")),
  self_test: await fileRecord(engineRoot, engineSelfTestPath),
  source: { git_commit: gitCommit, git_state: gitState },
};
await writeFile(path.join(engineRoot, "manifest.json"), `${JSON.stringify(engineManifest, null, 2)}\n`);

const pythonRoot = path.join(output, "python");
await copySourceTree(path.join(root, "channels", "python"), pythonRoot, {
  directoryNames: new Set(["build", "dist", "__pycache__", ".pytest_cache"]),
  suffixes: [".egg-info"],
});
await copyFile(publicLicense, path.join(pythonRoot, "LICENSE"));
await copyFile(path.join(root, "THIRD_PARTY_NOTICES.md"), path.join(pythonRoot, "THIRD_PARTY_NOTICES.md"));
const pythonEngineRoot = path.join(pythonRoot, "src", "deepbom", "_engine");
// The Python distribution reuses the canonical npm CLI and WASM bytes.
// Its platform runtime is a pinned pip dependency, not a copied Node binary.
await mkdir(path.join(pythonEngineRoot, "pkg"), { recursive: true });
await mkdir(path.join(pythonEngineRoot, "bin"), { recursive: true });
for (const relative of ["bin/deepbom.mjs", "bin/deepbom-self-test.onnx", "bin/capture-activation-evidence.py", "pkg/tflite_wasm_audit_bg.wasm", "pkg/gguf_lineage.wasm"])
  await copyFile(path.join(npmRoot, relative), path.join(pythonEngineRoot, relative));
const runtimeLock = JSON.parse(await readFile(path.join(root, "config/python-runtime.v1.json"), "utf8"));
const pythonMetadata = await readFile(path.join(pythonRoot, "pyproject.toml"), "utf8");
if (!pythonMetadata.includes(`dependencies = ["${runtimeLock.distribution}==${runtimeLock.version}"]`))
  throw new Error("Python runtime dependency differs from its reviewed lock.");
await copyFile(path.join(root, "config/python-runtime.v1.json"), path.join(pythonEngineRoot, "runtime.json"));
await writeFile(path.join(pythonEngineRoot, "manifest.json"), `${JSON.stringify({
  schema: "deepbom.python_engine.v2", version: packageDocument.version,
  version_contract: engineManifest.version_contract,
  entrypoint: await fileRecord(pythonEngineRoot, path.join(pythonEngineRoot, "bin/deepbom.mjs")),
  tflite_wasm: await fileRecord(pythonEngineRoot, path.join(pythonEngineRoot, "pkg/tflite_wasm_audit_bg.wasm")),
  gguf_lineage_wasm: await fileRecord(pythonEngineRoot, path.join(pythonEngineRoot, "pkg/gguf_lineage.wasm")),
  self_test: await fileRecord(pythonEngineRoot, path.join(pythonEngineRoot, "bin/deepbom-self-test.onnx")),
  capture_helper: await fileRecord(pythonEngineRoot, path.join(pythonEngineRoot, "bin/capture-activation-evidence.py")),
  runtime_lock: await fileRecord(pythonEngineRoot, path.join(pythonEngineRoot, "runtime.json")),
  source: { git_commit: gitCommit, git_state: gitState },
}, null, 2)}\n`);
const pythonDist = path.join(output, "python-dist");
await mkdir(pythonDist, { recursive: true });
const commonWheelFlag = process.argv.indexOf("--python-wheel");
if (commonWheelFlag >= 0) {
  const commonWheel = path.resolve(process.argv[commonWheelFlag + 1] || "");
  if (path.basename(commonWheel) !== `deepbom-${packageDocument.version}-py3-none-any.whl`)
    throw new Error("The shared Python wheel must match the release version.");
  await copyFile(commonWheel, path.join(pythonDist, path.basename(commonWheel)));
} else if (!process.argv.includes("--skip-wheel")) {
  run("python", ["-m", "build", "--wheel", "--outdir", pythonDist, pythonRoot]);
}
const wheelName = (await readdir(pythonDist)).find((name) => name.endsWith(".whl")) || null;

const cargoRoot = path.join(output, "cargo");
await copySourceTree(path.join(root, "channels", "cargo"), cargoRoot, {
  directoryNames: new Set(["target"]),
});

const hfRoot = path.join(output, "huggingface-space");
await cp(path.join(root, "channels", "huggingface"), hfRoot, { recursive: true });
if (withDist) {
  await cp(path.join(root, "dist"), path.join(hfRoot, "dist"), { recursive: true });
}

const manifest = {
  schema: "deepbom.channel_release.v1",
  version: packageDocument.version,
  source: { git_commit: gitCommit, git_state: gitState, tflite_wasm_source: relative(root, wasmSource) },
  license: { public_channels: "Apache-2.0", private_monorepo: "LicenseRef-DEEPBOM-Proprietary" },
  analysis_entrypoint: "bundled bin/deepbom.mjs",
  supported_formats: ["tflite", "onnx", "gguf", "safetensors", "coreml", "executorch"],
  supported_packages: ["onnx_external_data", "safetensors_sharded_repository", "coreml_mlpackage"],
  accelerator_contracts: [
    "accelerator_binding",
    "nvidia_accelerator_profile",
    "accelerator_profile_binding",
    "coreml_compute_plan",
    "edgetpu_compiler_evidence",
    "tensorrt_static_preflight",
    "tensorrt_parser_evidence",
    "tensorrt_engine_inspector",
    "tensorrt_llm_config_binding",
  ],
  acquisition_contracts: ["artifact_set", "remote_artifact_acquisition"],
  visualization_contracts: ["graph_ir", "visualization_manifest", "svg", "png", "html", "mermaid", "dot"],
  build_runtime: { node: process.versions.node, platform: process.platform, arch: process.arch },
  channels: {
    npm: { status: "built", runtime: "node>=20", package: relative(output, path.join(output, "npm", `deepbom-${packageDocument.version}.tgz`)) },
    python: { status: wheelName ? "universal_wheel_built" : "universal_wheel_source_built", runtime: "pinned_python_dependency", path: wheelName ? relative(output, path.join(pythonDist, wheelName)) : relative(output, pythonRoot) },
    cargo: { status: "launcher_ready_for_immutable_engine_matrix", runtime: "sha256_verified_release_engine", path: relative(output, cargoRoot) },
    mcpb: { status: "local_desktop_extension_built", runtime: "claude_desktop_node", path: relative(output, mcpb.bundlePath) },
    huggingface: { status: withDist ? "static_space_built" : "recipe_built", runtime: "browser", path: relative(output, hfRoot) },
  },
  artifacts: {
    npm_bundle: await fileRecord(output, path.join(npmRoot, "bin", "deepbom.mjs")),
    gguf_lineage_wasm: await fileRecord(output,path.join(engineRoot,"pkg","gguf_lineage.wasm")),
    tflite_wasm: await fileRecord(output, path.join(engineRoot, "pkg", "tflite_wasm_audit_bg.wasm")),
    standalone_engine: await fileRecord(output, executable),
    mcpb: await fileRecord(output, mcpb.bundlePath),
    ...(wheelName ? { python_wheel: await fileRecord(output, path.join(pythonDist, wheelName)) } : {}),
  },
  claim_boundary: "All channel adapters invoke the same bundled JavaScript and TFLite WASM analysis implementation. Static TensorRT and TensorRT-LLM contracts do not imply that NVIDIA runtime libraries are bundled or that runtime execution was observed. Publication readiness additionally requires a clean source state, a verified cross-platform wheel matrix, and registry authentication supplied outside the source tree.",
};
await writeFile(path.join(output, "channel-release-manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
console.log(`Built DEEPBOM channel artifacts at ${output}`);

function resolveOutput(args) {
  const index = args.indexOf("--output");
  return path.resolve(index >= 0 ? args[index + 1] : path.join(root, ".local-validation", "channel-release"));
}

function assertLocalOutput(candidate) {
  const allowed = path.join(root, ".local-validation") + path.sep;
  if (!candidate.startsWith(allowed)) throw new Error(`Channel output must stay under ${allowed}`);
}

async function copySourceTree(source, destination, { directoryNames = new Set(), suffixes = [] } = {}) {
  const sourceRoot = path.resolve(source);
  await cp(sourceRoot, destination, {
    recursive: true,
    filter(candidate) {
      const relativePath = path.relative(sourceRoot, candidate);
      if (!relativePath) return true;
      return relativePath.split(path.sep).every((part) =>
        !directoryNames.has(part) && !suffixes.some((suffix) => part.endsWith(suffix)));
    },
  });
}

function run(command, args) {
  const result = spawnSync(command, args, { cwd: root, encoding: "utf8", stdio: "pipe", maxBuffer: 128 * 1024 * 1024 });
  if (result.status !== 0) throw new Error(`${command} ${args.join(" ")} failed\n${result.error?.message || ""}\n${result.stdout || ""}\n${result.stderr || ""}`);
  if (result.stdout.trim()) console.log(result.stdout.trim());
  if (result.stderr.trim()) console.error(result.stderr.trim());
}

function runCapture(command, args) {
  const result = spawnSync(command, args, { cwd: root, encoding: "utf8", stdio: "pipe" });
  if (result.status !== 0) throw new Error(`${command} ${args.join(" ")} failed: ${result.stderr || result.error?.message || "unknown error"}`);
  return result.stdout;
}

async function fileRecord(base, file) {
  const bytes = await readFile(file);
  return { path: relative(base, file), byte_length: bytes.byteLength, sha256: createHash("sha256").update(bytes).digest("hex") };
}

async function assertChannelVersions(contract) {
  const sources = [
    ["package.json", /"version"\s*:\s*"([^"]+)"/, contract.npmVersion],
    ["bin/deepbom.mjs", /const VERSION = [^\n]+: "([^"]+)";/, contract.displayVersion],
    ["channels/python/pyproject.toml", /^version\s*=\s*"([^"]+)"/m, contract.pythonVersion],
    ["channels/python/src/deepbom/__init__.py", /^__version__\s*=\s*"([^"]+)"/m, contract.pythonVersion],
    ["channels/cargo/Cargo.toml", /^version\s*=\s*"([^"]+)"/m, contract.cargoVersion],
  ];
  for (const [relativePath, pattern, expected] of sources) {
    const source = await readFile(path.join(root, relativePath), "utf8");
    const observed = source.match(pattern)?.[1];
    if (observed !== expected) throw new Error(`Release version drift: expected ${relativePath}=${expected}, observed ${observed || "missing"}.`);
  }
}

async function resolveWindowsSignTool() {
  const configured = process.env.DEEPBOM_SIGNTOOL?.trim();
  if (configured) {
    await access(configured);
    return configured;
  }
  const located = spawnSync("where.exe", ["signtool.exe"], { encoding: "utf8", windowsHide: true });
  if (located.status === 0) return located.stdout.split(/\r?\n/).map((row) => row.trim()).find(Boolean);
  const kitsRoot = path.join(process.env["ProgramFiles(x86)"] || "C:\\Program Files (x86)", "Windows Kits", "10", "bin");
  const entries = await readdir(kitsRoot, { withFileTypes: true });
  const architecture = process.arch === "arm64" ? "arm64" : "x64";
  const versions = entries.filter((entry) => entry.isDirectory() && /^\d+\.\d+/.test(entry.name))
    .map((entry) => entry.name).sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
  for (const version of versions) {
    const candidate = path.join(kitsRoot, version, architecture, "signtool.exe");
    try { await access(candidate); return candidate; } catch { /* Continue through installed SDK versions. */ }
  }
  throw new Error("Windows SEA assembly requires signtool.exe to remove the invalidated Node Authenticode signature.");
}

function relative(base, file) {
  return path.relative(base, file).replaceAll(path.sep, "/");
}

function assertPublicBundleInputs(metafile, label) {
  const forbiddenPrefixes = [
    "protected/",
    "web/protected/",
    "docs/private/",
  ];
  const forbiddenFiles = new Set([
    "scripts/generate-ort-rulepack.mjs",
    "scripts/generate-tflite-delegate-rulepack.mjs",
    "scripts/generate-xnnpack-delegate-rulepack.mjs",
  ]);
  const inputs = Object.keys(metafile?.inputs || {}).map((input) => {
    const absolute = path.isAbsolute(input) ? input : path.resolve(root, input);
    return relative(root, absolute);
  });
  const escaped = inputs.filter((input) => input === ".." || input.startsWith("../"));
  if (escaped.length) throw new Error(`${label} bundle input escaped the repository root: ${escaped.join(", ")}`);
  const forbidden = inputs.filter((input) => forbiddenFiles.has(input)
    || forbiddenPrefixes.some((prefix) => input.startsWith(prefix)));
  if (forbidden.length) {
    throw new Error(`${label} bundle crossed the public/private source boundary:\n${forbidden.map((input) => `  - ${input}`).join("\n")}`);
  }
  const sourceMapOutputs = Object.keys(metafile?.outputs || {}).filter((output) => output.endsWith(".map"));
  if (sourceMapOutputs.length) throw new Error(`${label} bundle emitted source maps: ${sourceMapOutputs.join(", ")}`);
}
