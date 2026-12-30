#!/usr/bin/env node
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { validateArtifactEvidenceEnvelope } from "../../web/lib/artifact-evidence-envelope.js";

const options = parseOptions(process.argv.slice(2));
if (!options.evidence || !options.output) throw new Error("--evidence and --output are required.");
if ((await stat(path.resolve(options.evidence))).size > 16 * 1024 * 1024) throw new Error("Evidence exceeds 16 MiB.");
const evidenceBytes = await readFile(path.resolve(options.evidence));
const evidence = JSON.parse(evidenceBytes);
const validation = validateArtifactEvidenceEnvelope(evidence);
if (!validation.valid) throw new Error(`Invalid evidence envelope: ${validation.errors.join(", ")}`);
const statement = {
  _type: "https://in-toto.io/Statement/v1",
  subject: [{ name: evidence.identity.filename, digest: { sha256: evidence.identity.sha256 } }],
  predicateType: "https://deepbom.org/attestations/artifact-evidence/v1",
  predicate: {
    evidence_schema: evidence.schema,
    evidence_envelope_sha256: evidence.envelope_sha256,
    evidence_file_sha256: createHash("sha256").update(evidenceBytes).digest("hex"),
    analyzer: evidence.provenance?.analyzer || null,
    interpretation_boundary: evidence.evidence_boundary,
    claims_excluded: ["runtime_behavior", "task_quality", "safety", "regulatory_conformity"],
  },
};
if(options.artifact){
 const h=createHash('sha256');for await(const chunk of createReadStream(path.resolve(options.artifact)))h.update(chunk);
 if(h.digest('hex')!==evidence.identity.sha256)throw new Error('Original artifact SHA-256 does not match the evidence.');
}
if(options.format&&!['statement','predicate'].includes(options.format))throw new Error('Format must be statement or predicate.');
const output = path.resolve(options.output);
if([options.evidence,options.artifact].filter(Boolean).some(p=>path.resolve(p)===output))throw new Error('Output must not overwrite an input.');
await mkdir(path.dirname(output), { recursive: true });
await writeFile(output, `${JSON.stringify(options.format==="predicate"?statement.predicate:statement)}\n`, {encoding:"utf8",flag:"wx"});
console.log(`Wrote unsigned DeepBOM attestation predicate to ${output}. Sign and bind it in the caller's trusted release environment.`);

function parseOptions(args) {
  const parsed = {};
  for (let index = 0; index < args.length; index += 2) {
    const name = args[index];
    const value = args[index + 1];
    if (!name?.startsWith("--") || !value) throw new Error("Options must be --name value pairs.");
    if(!["evidence","output","artifact","format"].includes(name.slice(2))||Object.hasOwn(parsed,name.slice(2)))throw new Error("Unknown or repeated option.");
    parsed[name.slice(2)] = value;
  }
  return parsed;
}
