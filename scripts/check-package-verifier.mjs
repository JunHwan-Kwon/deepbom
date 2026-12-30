import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtemp,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import { createHash } from "node:crypto";
import { canonicalJson } from "../web/lib/report-utils.js";
import { createZipBlob } from "../web/lib/zip.js";
import { parseStoredZip, verifyAttestedMemberMap, verifyPackageBytes } from "./verify-package.mjs";

const encoder = new TextEncoder();
const unsigned = [
  { name: "engineering_report.md", data: "report" },
  { name: "manifest.json", data: "{}" },
  { name: "reports/review..json", data: "named evidence" },
  { name: "reports/모델😀.json", data: "Unicode evidence" },
  { name: "\ufeffnamed.json", data: "Leading name character" },
];
const files = unsigned.map((file) => {
  const bytes = encoder.encode(file.data);
  return { name: file.name, size: bytes.byteLength, sha256: sha256Hex(bytes) };
}).sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
const digestSet = { schema: "deepbom.package_member_digest_set.v1", files };
const packageHash = sha256Hex(encoder.encode(canonicalJson(digestSet)));
const kid = "deepbom-hs256-0123456789abcdefabcd";
const attestation = {
  schema: "deepbom.attestation.v2.2",
  signed_payload: {
    schema: "deepbom.attestation_payload.v2.2",
    signing_key: { kid, alg: "HS256" },
    package: {
      package_hash_sha256: packageHash,
      unsigned_package_members: files,
      path_normalization: "relative_posix_nfc",
      duplicate_member_policy: "reject_after_nfc_and_case_fold",
      undeclared_member_policy: "reject",
    },
    attestation_scope: {},
  },
  signature: { alg: "HS256", kid, value: "test-only" },
  verification_status: { package_hash_sha256: packageHash },
};
const zipFiles = [...unsigned, { name: "attestation.json", data: JSON.stringify(attestation) }];
const zipBytes = new Uint8Array(await createZipBlob(zipFiles).arrayBuffer());
const parsed = parseStoredZip(zipBytes);
if (parsed.size !== 6) throw new Error(`Expected 6 parsed ZIP members, received ${parsed.size}.`);
const result = verifyPackageBytes(zipBytes);
if (result.package_hash_sha256 !== packageHash || result.member_count !== 5) throw new Error("Valid package did not verify.");

const tampered = new Map(parsed);
tampered.set("engineering_report.md", encoder.encode("tampered"));
let rejected = false;
try {
  verifyAttestedMemberMap(tampered);
} catch {
  rejected = true;
}
if (!rejected) throw new Error("Tampered package member was not rejected.");

for (const unsafeNames of [
  ["../report.md"],
  ["/absolute/report.md"],
  ["Report.md", "report.md"],
  ["e\u0301vidence.json", "évidence.json"],
]) {
  const unsafe = new Map(parsed);
  unsafeNames.forEach((name, index) => unsafe.set(name, encoder.encode(`unsafe-${index}`)));
  let unsafeRejected = false;
  try {
    verifyAttestedMemberMap(unsafe);
  } catch {
    unsafeRejected = true;
  }
  if (!unsafeRejected) throw new Error(`Unsafe or colliding package member was not rejected: ${unsafeNames.join(", ")}`);
}

console.log("Package verifier check passed.");

function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

// Writer and verifier share one path contract; serialization cannot rename evidence.
for (const names of [['../report.md'], ['/report.md'], ['a\\b'], ['a//b'], ['a/./b'], [''],
  ['same', 'same'], ['Report.md', 'report.md'], ['e\u0301.json'], ['bad\u0000.json'], ['bad\ud800.json']]) {
  assert.throws(() => createZipBlob(names.map(name => ({name, data:'x'}))));
}
assert.throws(() => createZipBlob([{name:'a'.repeat(65536),data:''}]), /65535/);
assert.throws(() => createZipBlob([{name:'模'.repeat(21846),data:''}]), /65535/);
assert.throws(() => createZipBlob(Array.from({length:65535},(_,i)=>({name:String(i),data:''}))), /65534/);
assert.throws(() => createZipBlob([],{timestamp:new Date('invalid')}), /valid Date/);
const bomName='\ufeffnamed.json';
assert.deepEqual([...parseStoredZip(new Uint8Array(await createZipBlob([{name:bomName,data:'x'}]).arrayBuffer())).keys()],[bomName]);
const scratch=await mkdtemp(join(tmpdir(),'deepbom-zip-contract-'));
try {
  const binary=new Uint8Array([0,1,255,2]).subarray(1,3);
  await writeFile(join(scratch,'evidence.zip'),zipBytes);
  for (const [name,timestamp] of [['early',new Date(1979,0,1)],['late',new Date(2108,0,1)]]) {
    await writeFile(join(scratch,name+'.zip'),new Uint8Array(await createZipBlob([{name:'data.bin',data:binary}],{timestamp}).arrayBuffer()));
  }
  const checked=spawnSync('python3',['-c',`import sys,zipfile
from pathlib import Path
root=Path(sys.argv[1])
with zipfile.ZipFile(root/'evidence.zip') as z:
 assert z.testzip() is None
 assert z.read('reports/review..json') == b'named evidence'
 assert z.read('reports/모델😀.json') == b'Unicode evidence'
 assert z.read('\ufeffnamed.json') == b'Leading name character'
for name,expected in [('early',(1980,1,1,0,0,0)),('late',(2107,12,31,23,59,58))]:
 with zipfile.ZipFile(root/(name+'.zip')) as z:
  assert z.testzip() is None
  assert z.read('data.bin') == bytes([1,255])
  assert z.getinfo('data.bin').date_time == expected
`,scratch],{encoding:'utf8'});
  assert.equal(checked.status,0,checked.stderr);
} finally {await rm(scratch,{recursive:true,force:true});}
console.log('ZIP export contract: preserved member paths, Unicode/binary bytes, invalid/duplicate/oversized rejection and independent CRC/date checks passed.');
