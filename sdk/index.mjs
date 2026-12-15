import {LINEAGE_METHODS} from '../web/lib/lineage-profiles.js';
import {LINEAGE_POLICIES} from '../web/lib/lineage-policy.js';
/** Public Node SDK. All analysis and policy evaluation run in the packaged CLI. */
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const cli = fileURLToPath(new URL("../bin/deepbom.mjs", import.meta.url));
const defaults = { timeoutMs: 300_000, maxOutputBytes: 64 * 1024 * 1024 };
const limitKeys = Object.keys(defaults);
const auditKeys = [...limitKeys, "scan", "output", "sections", "gate", "policy", "expectedSha256", "tfMetagraph", "bomInput", "mergeBom", "bomRelationship", "expectedBomSha256", "bomVariant", "lineageImportance", "lineagePolicy", "lineageBaseline", "lineageMethod", "lineageBiasMethod", "lineageMapping", "lineageDeclaration", "lineageControls", "foldBatchNorm", "inputShapes", "fp16Risk"];

export class DeepBomError extends Error {
  constructor(message, { exitCode = null, document = null, cause } = {}) {
    super(message, { cause });
    this.name = this.constructor.name;
    this.code = this.constructor.code;
    this.exitCode = exitCode;
    this.document = document;
  }
  static code = "DEEPBOM_ERROR";
}
export class DeepBomInvocationError extends DeepBomError { static code = "INVOCATION_FAILED"; }
export class DeepBomPolicyBlocked extends DeepBomError { static code = "POLICY_BLOCKED"; }
export class DeepBomIncompleteBinding extends DeepBomError { static code = "INCOMPLETE_BINDING"; }
export class DeepBomIdentityMismatch extends DeepBomError { static code = "IDENTITY_MISMATCH"; }
export class DeepBomTimeout extends DeepBomError { static code = "TIMEOUT"; }
export class DeepBomOutputTooLarge extends DeepBomError { static code = "OUTPUT_TOO_LARGE"; }

export async function capabilities(options = {}) {
  checkOptions(options, limitKeys);
  return invoke(["capabilities", "--compact"], options);
}

export async function audit(artifact, options = {}) {
  checkOptions(options, auditKeys);
  const sections = names(options.sections);
  const output = choice(options.output ?? (sections.length ? "analysis" : "envelope"), "output", ["analysis", "envelope", "cyclonedx", "spdx", "spdx-3.0.1", "sarif"]);
  if (sections.length && output !== "analysis") throw new TypeError("sections require output='analysis'");
  if (options.gate != null && options.policy != null) throw new TypeError("gate and policy are mutually exclusive");
  const argv = ["audit", localPath(artifact), "--scan", choice(options.scan ?? "auto", "scan", ["auto", "structure", "integrity", "full"])];
  if(options.tfMetagraph!==undefined){if(!Number.isSafeInteger(options.tfMetagraph)||options.tfMetagraph<0)throw new TypeError('tfMetagraph must be a nonnegative integer');argv.push('--tf-metagraph',String(options.tfMetagraph));}
  if(options.mergeBom!=null){if(output!=='cyclonedx')throw new TypeError('mergeBom requires cyclonedx output');argv.push('--merge-bom',localPath(options.mergeBom));}
  if(options.bomRelationship!=null){if(!options.mergeBom||!['inventory','dependency'].includes(options.bomRelationship))throw new TypeError('bomRelationship requires mergeBom and inventory/dependency');argv.push('--bom-relationship',options.bomRelationship);}
  if(options.expectedBomSha256!=null){if(!options.mergeBom||!/^[a-fA-F0-9]{64}$/.test(options.expectedBomSha256))throw new TypeError('expectedBomSha256 requires mergeBom and a SHA-256');argv.push('--expected-bom-sha256',options.expectedBomSha256);}
  if(options.bomVariant!=null){if(!['cyclonedx','spdx','spdx-3.0.1'].includes(output))throw new TypeError('bomVariant requires a BOM output');argv.push('--bom-variant',choice(options.bomVariant,'bomVariant',['standard','extended']));}
  if(options.bomInput!=null){if(!['cyclonedx','spdx','spdx-3.0.1'].includes(output))throw new TypeError('bomInput requires a BOM output');argv.push('--bom-input',localPath(options.bomInput));}
  if (sections.length) argv.push("--section", sections.join(","));
  if (output !== "analysis") argv.push("--output-format", output);
  argv.push("--compact");
  if (options.gate != null) argv.push("--gate", choice(options.gate, "gate", ["defects"]));
  if (options.policy != null) argv.push("--policy", choice(options.policy, "policy", ["engineering", "regulatory"]));
  if (options.expectedSha256 != null) {
    if (typeof options.expectedSha256 !== "string" || !/^[0-9a-f]{64}$/i.test(options.expectedSha256)) throw new TypeError("expectedSha256 must contain 64 hexadecimal characters");
    argv.push("--expected-sha256", options.expectedSha256.toLowerCase());
  }
  if(options.lineageBaseline!=null)argv.push('--lineage-baseline',localPath(options.lineageBaseline));
  argv.push(...lineageArgs(options));
  if(options.fp16Risk!=null){if(typeof options.fp16Risk!=='boolean')throw new TypeError('fp16Risk must be boolean');if(options.fp16Risk)argv.push('--fp16-risk');}
  if(options.inputShapes!=null){
    if(!options.inputShapes||typeof options.inputShapes!=='object'||Array.isArray(options.inputShapes))throw new TypeError('inputShapes must map names to shapes');
    for(const [name,shape] of Object.entries(options.inputShapes)){if(!name||name.includes('=')||!Array.isArray(shape)||!shape.length||shape.some(d=>!Number.isSafeInteger(d)||d<1))throw new TypeError('Invalid named input shape');argv.push('--input-shape',name+'='+shape.join(','));}
  }
  return invoke(argv, options);
}

export async function inspect(artifact, options = {}) {
  checkOptions(options, auditKeys.filter(key => !["output", "sections", "bomInput", "mergeBom", "bomRelationship", "expectedBomSha256"].includes(key)));
  try {
    return summaryFrom(await audit(artifact, { ...options, sections: ["summary"] }));
  } catch (error) {
    // A policy rejection still contains the same summary shape as a success.
    if (error instanceof DeepBomPolicyBlocked && error.document) error.document = summaryFrom(error.document);
    throw error;
  }
}

const lineageKeys=['lineageImportance', 'lineagePolicy','lineageMethod','lineageBiasMethod','lineageMapping','lineageDeclaration','lineageControls','foldBatchNorm'];
function lineageArgs(options){
  const args=[];
  if(options.lineageImportance!=null)args.push('--lineage-importance',localPath(options.lineageImportance));
  if(options.lineagePolicy!=null)args.push('--lineage-policy',choice(options.lineagePolicy,'lineagePolicy',LINEAGE_POLICIES));
  if(options.lineageMethod!=null)args.push('--lineage-method',choice(options.lineageMethod,'lineageMethod',LINEAGE_METHODS));
  if(options.lineageBiasMethod!=null)args.push('--lineage-bias-method',choice(options.lineageBiasMethod,'lineageBiasMethod',['nearest_even','nearest_even_fp32']));
  if(options.lineageControls!=null)args.push('--lineage-controls',localPath(options.lineageControls));
  if(options.lineageDeclaration!=null)args.push('--lineage-declaration',localPath(options.lineageDeclaration));
  if(options.lineageMapping!=null)args.push('--lineage-mapping',localPath(options.lineageMapping));
  if(options.foldBatchNorm!=null){if(typeof options.foldBatchNorm!=='boolean')throw new TypeError('foldBatchNorm must be boolean');if(options.foldBatchNorm)args.push('--fold-batchnorm');}
  return args;
}
/** Complete paired ONNX values; mismatch/incomplete errors retain the receipt in error.document. */
export async function lineage(baseline,candidate,options={}){
  checkOptions(options,[...limitKeys,...lineageKeys,'output','bomVariant']);
  const args=['lineage',localPath(baseline),localPath(candidate),'--compact',...lineageArgs(options)];
  if(options.output!=null)args.push('--output-format',choice(options.output,'output',['json','cyclonedx','spdx','spdx-3.0.1']));
  if(options.bomVariant!=null)args.push('--bom-variant',choice(options.bomVariant,'bomVariant',['standard','extended']));
  return invoke(args,options);
}
export async function diff(baseline, candidate, options = {}) {
  checkOptions(options, [...limitKeys, ...lineageKeys, 'changePolicy', 'tensorsOnly']);
  if (options.tensorsOnly != null && typeof options.tensorsOnly !== 'boolean') throw new TypeError('tensorsOnly must be boolean');
  const args=['diff',localPath(baseline),localPath(candidate),'--compact',...lineageArgs(options),...(options.tensorsOnly?['--tensors']:[])];
  if(options.changePolicy!=null)args.push('--change-policy',localPath(options.changePolicy));
  return invoke(args,options);
}

/** Read-only saved optimization evidence; version 2 adds bounded facts and validation. */
export async function optimizationQuery(report, options = {}) {
  checkOptions(options,[...limitKeys,'version','section','subject','search','offset','limit','maxBytes','sort','expectedSha256']);
  const argv=['optimization-report',localPath(report)];
  for(const [key,flag] of Object.entries({version:'query-version',section:'section',subject:'subject',search:'search',offset:'offset',limit:'limit',maxBytes:'max-bytes',sort:'sort',expectedSha256:'expected-sha256'})) {
    if(options[key]===undefined)continue;
    if(['version','offset','limit','maxBytes'].includes(key) ? !Number.isSafeInteger(options[key]) : typeof options[key]!=='string')throw new TypeError(`Invalid ${key}`);
    argv.push(`--${flag}`,String(options[key]));
  }
  return invoke(argv,options);
}

/** Explicit numerical inspection of stored weights and/or imported captures. */
export async function numericalEvidence(artifact, options = {}) {
  checkOptions(options, [...limitKeys, "weights", "weightBaseline", "weightOptions", "weightMapping", "activationCapture", "activationBaseline", "expectedSha256"]);
  if (options.weights != null && typeof options.weights !== "boolean") throw new TypeError("weights must be boolean");
  const weights = options.weights === true || ["weightBaseline", "weightOptions", "weightMapping"].some(key => options[key] != null);
  if (!weights && options.activationCapture == null) throw new TypeError("Select weights or provide activationCapture");
  if (options.activationBaseline != null && options.activationCapture == null) throw new TypeError("activationBaseline requires activationCapture");
  if (options.weightMapping != null && options.weightBaseline == null) throw new TypeError("weightMapping requires weightBaseline");
  const argv = ["audit", localPath(artifact), "--compact"];
  const sections = ["model_ir", "numerical_evidence_bundle", "numerical_details"];
  if (weights) { argv.push("--weight-analysis"); sections.push("weight_ir", "weight_analysis"); }
  if (options.weightBaseline != null) sections.push("weight_comparison");
  if (options.activationCapture != null) sections.push("activation_ir");
  if (options.activationBaseline != null) sections.push("activation_baseline_ir");
  for (const [key, flag] of Object.entries({ weightBaseline: "--weight-baseline", weightOptions: "--weight-options", weightMapping: "--weight-mapping", activationCapture: "--activation-evidence", activationBaseline: "--activation-baseline" })) {
    if (options[key] != null) argv.push(flag, localPath(options[key]));
  }
  if (options.expectedSha256 != null) {
    if (typeof options.expectedSha256 !== "string" || !/^[0-9a-f]{64}$/i.test(options.expectedSha256)) throw new TypeError("expectedSha256 must contain 64 hexadecimal characters");
    argv.push("--expected-sha256", options.expectedSha256.toLowerCase());
  }
  argv.push("--section", sections.join(","));
  return invoke(argv, options);
}

export async function captureContract(artifact, options = {}) {
  checkOptions(options, limitKeys);
  return invoke(["contract", "capture", localPath(artifact), "--compact"], options);
}

export async function verifyContract(artifact, contract, options = {}) {
  checkOptions(options, limitKeys);
  return invoke(["verify", localPath(artifact), "--contract", localPath(contract), "--compact"], options);
}

export async function verifyBom(artifact, bom, options = {}) {
  checkOptions(options, [...limitKeys, "componentRef"]);
  const argv = ["verify", localPath(artifact), "--bom", localPath(bom), "--compact"];
  if (options.componentRef != null) {
    if (typeof options.componentRef !== "string" || !options.componentRef.trim() || options.componentRef.includes("\0")) throw new TypeError("componentRef must be a non-empty bom-ref");
    argv.push("--component-ref", options.componentRef.trim());
  }
  return invoke(argv, options);
}

function summaryFrom(selection) {
  const summary = selection.sections?.summary;
  if (selection.schema !== "deepbom.analysis_selection.v1" || summary?.schema !== "deepbom.review_summary.v1") {
    throw new DeepBomInvocationError("The engine returned an incompatible review summary.");
  }
  return summary;
}

function localPath(value) {
  if (typeof value !== "string" || !value || value.includes("\0") || /^[a-z][a-z0-9+.-]*:\/\//i.test(value)) throw new TypeError("SDK paths must be non-empty local filesystem paths");
  return path.resolve(value);
}
function checkOptions(options, allowed) {
  if (!options || typeof options !== "object" || ![Object.prototype, null].includes(Object.getPrototypeOf(options))) throw new TypeError("options must be a plain object with own properties");
  for (const key of Reflect.ownKeys(options)) {
    if (typeof key !== "string" || !allowed.includes(key)) throw new TypeError(`Unsupported SDK option: ${String(key)}`);
    if (!Object.getOwnPropertyDescriptor(options, key).enumerable) throw new TypeError(`SDK option must be enumerable: ${key}`);
  }
}
function choice(value, field, allowed) {
  if (!allowed.includes(value)) throw new TypeError(`${field} must be one of: ${allowed.join(", ")}`);
  return value;
}
function names(values) {
  if (values == null) return [];
  if (!Array.isArray(values) || values.some(value => typeof value !== "string" || !/^[a-z0-9_.-]+$/i.test(value))) throw new TypeError("sections must be an array of section names");
  return [...new Set(values)];
}

async function invoke(argv, options) {
  const timeoutMs = options.timeoutMs ?? defaults.timeoutMs;
  const maxOutputBytes = options.maxOutputBytes ?? defaults.maxOutputBytes;
  for (const [key, value] of Object.entries({ timeoutMs, maxOutputBytes })) {
    if (!Number.isSafeInteger(value) || value <= 0 || (key === "timeoutMs" && value > 2_147_483_647)) throw new TypeError(`${key} must be a positive bounded integer`);
  }
  let directory;
  let failure;
  try {
    directory = await mkdtemp(path.join(tmpdir(), "deepbom-sdk-"));
    const output = path.join(directory, "result.json");
    const { exitCode, diagnostic } = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [cli, ...argv, "--output", output], { shell: false, windowsHide: true, stdio: ["ignore", "ignore", "pipe"] });
      let diagnostic = Buffer.alloc(0);
      let timedOut = false;
      let spawnError;
      const timer = setTimeout(() => { timedOut = true; child.kill("SIGKILL"); }, timeoutMs);
      child.stderr.on("data", chunk => { diagnostic = Buffer.concat([diagnostic, chunk]).subarray(-16_384); });
      child.on("error", error => { spawnError = error; });
      child.on("close", (exitCode, signal) => {
        clearTimeout(timer);
        if (timedOut) reject(new DeepBomTimeout(`DEEPBOM exceeded timeoutMs=${timeoutMs}.`));
        else if (spawnError) reject(new DeepBomInvocationError("Could not start the packaged DEEPBOM engine.", { cause: spawnError }));
        else if (signal) reject(new DeepBomInvocationError(`DEEPBOM was terminated by ${signal}.`));
        else resolve({ exitCode, diagnostic: diagnostic.toString("utf8").trim() });
      });
    });
    let document = null;
    const info = await stat(output).catch(error => { if (error.code === "ENOENT") return null; throw error; });
    if (info) {
      if (info.size > maxOutputBytes) throw new DeepBomOutputTooLarge(`DEEPBOM result is ${info.size} bytes; maxOutputBytes is ${maxOutputBytes}.`, { exitCode });
      try {
        document = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(await readFile(output)), (_key, value) => {
          if (typeof value === "number" && !Number.isFinite(value)) throw new Error("JSON number exceeds the finite floating-point range");
          return value;
        });
      }
      catch (cause) { throw new DeepBomInvocationError("DEEPBOM returned invalid JSON.", { exitCode, cause }); }
      if (!document || typeof document !== "object" || Array.isArray(document)) throw new DeepBomInvocationError("DEEPBOM JSON result must be an object.", { exitCode });
    }
    if (exitCode === 0 && document) return document;
    const Failure = { 2: DeepBomPolicyBlocked, 3: DeepBomIncompleteBinding, 4: DeepBomIdentityMismatch }[exitCode] || DeepBomInvocationError;
    throw new Failure(diagnostic || `DEEPBOM exited ${exitCode} without a usable result.`, { exitCode, document });
  } catch (error) {
    failure = error instanceof DeepBomError ? error : new DeepBomInvocationError("Could not invoke or read the packaged DEEPBOM engine.", { cause: error });
    throw failure;
  } finally {
    if (directory) {
      try { await rm(directory, { recursive: true, force: true }); }
      catch (cause) { if (!failure) throw new DeepBomInvocationError("Could not clean up DEEPBOM temporary output.", { cause }); }
    }
  }
}

/** The request and result contracts are shared with browser workers and MCP. */
export async function evidenceWorkflow(request, options = {}) {
  checkOptions(options, [...limitKeys, "files"]);
  if (!request || typeof request !== "object" || Array.isArray(request)) throw new TypeError("request must be a document");
  const directory=await mkdtemp(path.join(tmpdir(),"deepbom-evidence-"));
  try {
    const filename=path.join(directory,"request.json");
    const text=JSON.stringify(request);if(Buffer.byteLength(text)>16*1024*1024)throw new TypeError("Request exceeds 16 MiB");
    await writeFile(filename,text,{mode:0o600});
    const argv=["evidence-workflow",filename];
    if(options.files!==undefined){
      if(!Array.isArray(options.files)||options.files.length>256)throw new TypeError("files must be a bounded list");
      for(const f of options.files){if(!f||Object.keys(f).some(k=>!["sha256","path"].includes(k))||!/^[a-f0-9]{64}$/.test(f.sha256))throw new TypeError("File needs sha256 and local path");argv.push("--file",f.sha256+":"+localPath(f.path));}
    }
    return await invoke(argv,options);
  } finally { await rm(directory,{recursive:true,force:true}); }
}
