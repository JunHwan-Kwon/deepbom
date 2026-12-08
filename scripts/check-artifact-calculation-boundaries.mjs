import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { analyzeOnnxModel, estimateOnnxMacs } from "../web/onnx.js";
import { parseMetadataModel, readMetadataModelFile } from "../web/lib/metadata-model-adapters.js";
import { scanSerializedTensorPayloads, visitSerializedTensorValues } from "../web/lib/tensor-numerical-integrity.js";
import { buildOnnxRuntimeShapeBinding } from "../web/lib/onnx-runtime-shape-binding.js";
import { getArtifactIrContext } from "../web/lib/artifact-ir-context.js";
import * as f from "./onnx-proto-fixture.mjs";

// Byte builders have no dependency on the production parser, scalar registry,
// or cost formulas. Expected moments come from Python rational arithmetic.
const u32 = (n, little = true) => { const b = Buffer.alloc(4); b[little ? "writeUInt32LE" : "writeUInt32BE"](n); return b; };
const u64 = (n, little = true) => { const b = Buffer.alloc(8); b[little ? "writeBigUInt64LE" : "writeBigUInt64BE"](BigInt(n)); return b; };
const string = (s, little) => Buffer.concat([u64(Buffer.byteLength(s), little), Buffer.from(s)]);
function doubles(values, little = true) {
  const b = Buffer.alloc(values.length * 8);
  values.forEach((v, i) => b[little ? "writeDoubleLE" : "writeDoubleBE"](v, 8 * i));
  return b;
}
function safe(payload, shape, dtype = "F64", metadata) {
  const header = Buffer.from(JSON.stringify({ ...(metadata === undefined ? {} : { __metadata__: metadata }), weight: { dtype, shape, data_offsets: [0, payload.length] } }));
  return Buffer.concat([u64(header.length), header, payload]);
}
function gguf(payload, rows, { metadata = [], little = true } = {}) {
  const fields = metadata.flatMap(([key, type, value]) => [string(key, little), u32(type, little),
    type === 8 ? string(value, little) : type === 6 ? (() => { const b = Buffer.alloc(4); b[little ? "writeFloatLE" : "writeFloatBE"](value); return b; })() : u32(value, little)]);
  const tensors = rows.flatMap(({ name, shape, offset = 0, type = 28 }) => [string(name, little), u32(shape.length, little), ...shape.map(n => u64(n, little)), u32(type, little), u64(offset, little)]);
  const header = Buffer.concat([Buffer.from("GGUF"), u32(3, little), u64(rows.length, little), u64(metadata.length, little), ...fields, ...tensors]);
  return Buffer.concat([header, Buffer.alloc((32 - header.length % 32) % 32), payload]);
}
async function inspect(bytes, format, chunkBytes = 17) {
  const analysis = parseMetadataModel(bytes, `test.${format}`, bytes.length, format);
  const integrity = await scanSerializedTensorPayloads(bytes, analysis, { chunkBytes });
  return { analysis, integrity };
}
const oracle = spawnSync("python3", ["-c", String.raw`
import decimal, fractions, json, math, random, sys
decimal.getcontext().prec=1800
F=fractions.Fraction
r=random.Random(20261203)
cases=[[],[1e16,1,-1e16],[1e308,1,-1e308],[1e308,1e308],[sys.float_info.max]*2,[math.ulp(0.0),0],[0.0,-0.0],[3,4],[1e16,1,-1e16]*683]
for i in range(24):
 cases.append([math.ldexp(r.uniform(-1,1),r.randrange(-1070,1024)) for _ in range(r.randrange(1,25))])
def finite(x):return x if math.isfinite(x) else None
def sqrt(q):return finite(float((decimal.Decimal(q.numerator)/decimal.Decimal(q.denominator)).sqrt()))
rows=[]
for x in cases:
 n=len(x);xs=list(map(F,x));squares=sum(v*v for v in xs)
 rows.append(dict(values=x,mean=float(sum(xs)/n) if n else None,l2=sqrt(squares) if n else None,rms=sqrt(squares/n) if n else None))
print(json.dumps(rows,allow_nan=False))
`], { encoding: "utf8", maxBuffer: 2 * 1024 * 1024 });
assert.equal(oracle.status, 0, oracle.stderr);
let comparisons = 0;
for (const row of JSON.parse(oracle.stdout)) for (const values of [row.values, [...row.values].reverse()]) {
  for (const format of ["safetensors", "gguf-le", "gguf-be"]) {
    const little = format !== "gguf-be", payload = doubles(values, little);
    const bytes = format === "safetensors" ? safe(payload, [values.length]) : gguf(payload, [{ name: "weight", shape: [values.length] }], { little });
    const { integrity } = await inspect(bytes, format === "safetensors" ? format : "gguf");
    const t = integrity.tensor_records[0];
    for (const [actual, expected] of [[t.arithmetic_mean_finite, row.mean], [t.l2_norm_finite, row.l2], [t.rms_finite, row.rms]]) {
      assert(actual === expected, `${format} independently calculated moments: ${actual} != ${expected}`); comparisons++;
    }
    assert.equal(t.payload_sha256, createHash("sha256").update(payload).digest("hex"));
    assert.equal(t.value_count, values.length);
    assert(!JSON.stringify(t).includes("undefined"));
  }
}
for (const [values, expected] of [[[NaN, Infinity, -Infinity], null], [[NaN, 1, 2], 1.5]]) {
  const { integrity } = await inspect(safe(doubles(values), [values.length]), "safetensors");
  assert.equal(integrity.tensor_records[0].arithmetic_mean_finite, expected);
}
// Keep uint64 endpoints exact; this path explicitly withholds floating moments.
const integers = Buffer.concat([u64(9007199254740993n), u64(18446744073709551615n)]);
const integerRecord = (await inspect(safe(integers, [2], "U64"), "safetensors")).integrity.tensor_records[0];
assert.equal(integerRecord.minimum_finite_decimal, "9007199254740993");
assert.equal(integerRecord.maximum_finite_decimal, "18446744073709551615");
assert.equal(integerRecord.arithmetic_mean_finite, null);
for (const metadata of [false, 0, "", []]) assert.throws(() => parseMetadataModel(safe(Buffer.alloc(0), [0], "F64", metadata), "x.safetensors", undefined, "safetensors"), /__metadata__/);
for (const metadata of [null, {}, { producer: "test" }]) await inspect(safe(Buffer.alloc(0), [0], "F64", metadata), "safetensors");

const rows = [{ name: "a", shape: [4] }, { name: "b", shape: [4], offset: 32 }];
for (const [metadata, pattern] of [
  [[["general.name", 8, "first"], ["general.name", 8, "last"]], /duplicate GGUF metadata key/],
  [[["general.alignment", 6, 32]], /UINT32/],
]) assert.throws(() => parseMetadataModel(gguf(Buffer.alloc(64), rows, { metadata }), "x.gguf", undefined, "gguf"), pattern);
assert.throws(() => parseMetadataModel(gguf(Buffer.alloc(64), rows.map(r => ({ ...r, name: "same" }))), "x.gguf", undefined, "gguf"), /duplicate GGUF tensor name/);
// Every participant must be excluded, including the first range, a containing
// range and an overlapping chain. A disjoint tensor still has valid evidence.
for (const badRows of [
  [{ name: "a", shape: [4] }, { name: "b", shape: [4] }],
  [{ name: "a", shape: [12] }, { name: "b", shape: [4], offset: 32 }, { name: "c", shape: [8], offset: 64 }],
  [{ name: "a", shape: [8] }, { name: "b", shape: [8], offset: 32 }, { name: "c", shape: [8], offset: 64 }],
  [{ name: "a", shape: [4], offset: 1 }],
  [{ name: "a", shape: [4], offset: 1024 }],
]) {
  const bytes = gguf(Buffer.alloc(288), [...badRows, { name: "valid", shape: [4], offset: 256 }]);
  const { analysis, integrity } = await inspect(bytes, "gguf");
  assert.equal(analysis.tensor_inventory.status, "invalid");
  assert.equal(analysis.tensor_storage_summary.status, "invalid_tensor_storage_ranges");
  assert.equal(integrity.status, "partial");
  assert.equal(integrity.assessed_tensor_count, 1);
  assert.equal(integrity.assessed_tensor_bytes, 32);
  for (const tensor of analysis.tensors.slice(0, -1)) {
    assert.match(tensor.storage_status, /^invalid_/);
    const result = await visitSerializedTensorValues(bytes, analysis, tensor, () => assert.fail("invalid range must not be decoded"));
    assert.equal(result.status, "not_assessed");
  }
}

function graph(nodes, out = "y", extraInputs = [], initializers = [], opsets = []) {
  return Buffer.concat([f.model(nodes, [f.tensor("w", 1, [3, 4], f.float32(Array(12).fill(1))), ...initializers],
    [f.valueInfo("x", 1, [2, 3]), ...extraInputs], [f.valueInfo(out, 1, [2, 4])], 18), ...opsets]);
}
const mm = f.node("MatMul", "mm", ["x", "w"], ["y"]);
const regular = analyzeOnnxModel(graph([mm]), "normal.onnx");
assert.equal(regular.total_macs, 24);
for (const [op, domain] of [["Mystery", ""], ["MatMul", "com.example"]]) {
  const imported = domain ? [f.bytesField(8, f.message([f.stringField(1, domain), f.varintField(2, 1)]))] : [];
  const analysis = analyzeOnnxModel(graph([mm, f.node(op, "opaque", ["y", "w"], ["z"], domain)], "z", [], [], imported), "opaque.onnx");
  assert.equal(analysis.total_macs, null);
  assert.equal(analysis.total_macs_decimal, null);
  assert.equal(analysis.mac_assessment.status, "partially_assessed");
  assert.equal(analysis.mac_assessment.total_assessed_macs, 24);
  assert.equal(analysis.mac_assessment.not_assessed_compute_ops, 1);
  assert.notEqual(analysis.dynamic_shape_cost_contract.total_macs_formula?.status, "exact_symbolic_integer_polynomial");
  analysis.model_sha256 = "a".repeat(64);
  const ir = getArtifactIrContext(analysis, { filename: "opaque.onnx", format: "onnx", sha256: analysis.model_sha256 }).artifact_ir;
  assert.equal(ir.graph.totals.macs, null);
  assert.equal(ir.graph.totals.assessed_macs.decimal, "24");
  assert.equal(ir.graph.totals.mac_assessment.status, "partial");
  const binding = buildOnnxRuntimeShapeBinding(analysis, {});
  assert.equal(binding.runtime_bound_complete_macs_decimal, null);
  assert.equal(binding.remaining_unassessed_mac_op_count, 1);
}
const branch = name => f.graphProto([mm], [], [], [f.valueInfo("y", 1, [2, 4])], name);
const ifNode = f.message([f.stringField(1, "condition"), f.stringField(2, "y"), f.stringField(4, "If"),
  ...["then_branch", "else_branch"].map(name => f.bytesField(5, f.message([f.stringField(1, name), f.bytesField(6, branch(name)), f.varintField(20, 5)])))]);
const conditional = analyzeOnnxModel(graph([ifNode], "y", [f.valueInfo("condition", 9, [])]), "if.onnx");
assert.equal(conditional.total_macs, null, "unbound branch execution must not become zero MACs");
assert.equal(conditional.ops[0].macs_status, "not_assessed");

// Exact counts above 2^53 must survive a runtime shape binding without using
// the deliberately absent Number mirror. No gigantic allocation is necessary.
for (const staticAssessed of [true, false]) {
  const analysis = structuredClone(regular);
  analysis.model_sha256 = "a".repeat(64);
  analysis.tensors.find(t => t.name === "x").shape = [Number.MAX_SAFE_INTEGER, 3];
  analysis.tensors.find(t => t.name === "y").shape = [Number.MAX_SAFE_INTEGER, 4];
  analysis.dynamic_shape_cost_contract = { symbols: [] };
  Object.assign(analysis.ops[0], { macs: null, macs_decimal: staticAssessed ? "108086391056891892" : null, macs_status: staticAssessed ? "assessed" : "not_assessed" });
  const binding = buildOnnxRuntimeShapeBinding(analysis, {});
  assert.equal(binding.runtime_bound_complete_macs_decimal, "108086391056891892");
  assert.equal(binding.runtime_bound_complete_macs, null);
}
console.log(`Artifact calculation boundaries passed: ${comparisons} independent file-decoded moment comparisons, exact uint64 extraction, ambiguous GGUF rejection, invalid range isolation, opaque/nested ONNX coverage, and large-count runtime bindings.`);
