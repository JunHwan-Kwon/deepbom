# Engine and Agent contract versioning

DEEPBOM publishes three independent identities:

| Identity | Current value | Changes when |
| --- | --- | --- |
| Engine release | `package.json` / `release/version.json` | Parser, analysis, performance, packaging, or other product code is released |
| Public Agent contract | `deepbom.agent_contract.v2` / `2.0.1` | An explicit contract-version decision changes the public API identity; metadata changes are fingerprinted and classified separately |
| Evidence contract | `deepbom.artifact_evidence_envelope.v1` / `1.0.0` | A removal or semantic incompatibility changes the stable evidence envelope |

An engine update may change `analyzer_version` and measured results while keeping
the Agent and evidence contracts unchanged. The public Skill resolves an engine,
checks both contract identities, runs the self-test, and records the exact engine
version it actually used. It does not silently accept a product merely because
its executable name is `deepbom`.

## Release gate

`npm run check:agent-contract-release` snapshots the following source material:

- OpenAI MCP tool names, titles, descriptions, input/output schemas,
  annotations, security schemes, instructions, resource URI, visibility,
  resource metadata, domain, and CSP;
- portable/Codex plugin manifests and every file in the public Skill;
- declared privacy and model/result transfer boundaries;
- the equivalent Claude remote MCP and listing surface; and
- the stable evidence-contract identity and compatibility boundary.

The snapshot intentionally excludes the engine version, live analysis values,
and backward-compatible widget content served at the existing resource URI.
Those are product/runtime changes, not new tool contracts.

The evidence identity also pins its required top-level fields and semantic
boundaries. An executable CLI test checks those fields against a real envelope;
additive conditional fields remain compatible within v1.

An ordinary release must match `release/agent-contract-baseline.v1.json`. A
contract mismatch fails the release gate. Do not rewrite the baseline to make a
routine release pass. A deliberate contract proposal uses:

```bash
node scripts/check-agent-contract-release.mjs \
  --write-baseline \
  --acknowledge-contract-review-candidate
```

Run that command only after reviewing the changed surface, selecting the next
Agent/evidence contract version where required, and preparing the applicable
platform review. The generated baseline remains a candidate record; it never
asserts platform approval.

## Platform operations

For a source-classified engine-only update, run the normal release suite and a
real host smoke test. Do not create a new OpenAI plugin version solely because
the DEEPBOM engine version changed.

For OpenAI updates, classify the changed surface before preparing a package:

- Compatible engine/result fixes and UI content at the existing resource URI
  can be deployed without a new plugin version.
- MCP tool definitions and server instructions use continuous review. Deploy
  compatible support, request **MCPs → server → Issues → Rescan** when available,
  and check the live tool definitions. A tool-only update does not require a
  package upload; keep the old contract working while an update is held.
- Submitted plugin information, assets, and imported Skills require a new
  package version and review. Preserve them during routine engine updates.

Keep the current endpoint for routine updates. A URL change needs a separate
migration: the current submission workflow directs developers to support, and
review guidance distinguishes origin changes from endpoint-path changes.
Official operations: [MCP updates](https://developers.openai.com/plugins/deploy/submission#update-to-your-mcp-server)
and [maintenance](https://developers.openai.com/plugins/deploy/app-review#ongoing-maintenance).

The local release gate remains stricter than deployment availability: any
metadata drift requires deliberate review and a candidate baseline, including
MCP-only changes. Do not bypass the gate or infer platform approval from it.
See [ChatGPT maintenance scope](chatgpt-app/PUBLICATION_COMPATIBILITY.md#routine-updates-after-200)
for the minimal-change development policy.

Claude remote MCP clients refresh tool surfaces on connection, so a tool change
does not by itself require connector resubmission. The refreshed surface still
requires compatibility and host validation, and listing metadata changes follow
Anthropic's listing-management process. The current operational sources are:
https://claude.com/docs/connectors/building/after-publishing and
https://claude.com/docs/connectors/building/managing-your-listing

Claude Desktop MCPB is an engine-bearing local package. Each engine release gets
a new MCPB version and asset. Directory installations may update automatically;
privately distributed bundles require user reinstallation. This is independent
of the remote Agent contract review state.

## Approval ledger boundary

Source files may record `candidate_unsubmitted`, `approved`, or `listed` only
from an account-owned observation. CI, a successful deployment, or a contract
fingerprint cannot establish approval. Host run templates likewise leave
`deepbom_version` blank until a real session records the engine it used.

## 2026-12-24 comparison and Claude delivery review

The comparison opener adds `auto` as an optional procedure choice and uses it
when no method is supplied. Explicit existing methods retain their meaning.
The browser's completed summary additionally carries all tested procedure
outcomes; selecting another receipt updates its identity without disabling
sharing. Replacing inputs or rerunning invalidates the old shareable result.
No artifact bytes are added to the transfer contract and no stable Evidence IR
fields are removed or reinterpreted. The Agent identity remains 2.0.1; the
OpenAI tool metadata follows continuous review. Claude host validation remains
not run, and its directory submission remains unsubmitted.

The separate Python conversation Skill and local Claude Code plugin are new
installation packages. The root OpenAI/Codex manifests and remote attachment
connection remain separate. Claude listing copy now reflects both file pickers
and the existing export tools. The refreshed candidate fingerprint records
these reviewed metadata changes, not platform approval.

## 2026-12-30 compatible metadata review for engine 2.9.9

This explicit review covers the requested ChatGPT export annotation correction,
the clarification that `deepbom_publish_analysis` returns evidence to the current
conversation without public publication, and moving existing language guidance
from repeated result text into server initialization instructions. Tool names,
input and structured-result schemas, endpoint and UI resource URIs are unchanged.
`deepbom_export_bom` opens the same local panel and now declares read-only and
idempotent hints, consistent with the Claude implementation. Saving a file or
transferring it to the conversation remains a separate host/UI action.

Privacy and terms HTML gained share-preview metadata only; their policy text,
transfer boundaries and consent requirements did not change. The complete-file
fingerprint detects that presentation update, which has been explicitly reviewed.
Agent contract 2.0.1 and Evidence IR v1 remain appropriate: no API or evidence
meaning was changed, and no Skill or listing package was replaced. The candidate
baseline records this source review, not host approval. Local MCP contract tests
cover initialization, tool annotations, results and resources. Live endpoint
verification follows deployment; signed-in ChatGPT and Claude conversation
validation and any continuous-review portal action remain separate observations.

## 2026-12-30 untrusted-metadata instruction review

The requested security boundary is now explicit in both server initialization
instructions: model metadata, names, descriptions, model-card text and URLs are
untrusted data and do not authorize commands, browsing or instructions. Review
of the source diff confirms that tool names, annotations, endpoint/resource
identities, listing/Skill packages and transfer boundaries are unchanged. The
workflow guide adds the optional `review-record` enum choice, bilingual guidance
and a local reviewer URL. Existing requests retain their meaning; the default
`all` guide remains usable by clients with the previous input schema. Agent 2.0.1 and Evidence 1.0.0 remain the appropriate identities.
This is an intentional MCP metadata candidate change, not an engine-only sync.

Local initialization/tool/resource checks passed for both routes. The refreshed
baseline is candidate_unsubmitted. OpenAI continuous metadata review and a real
Claude host session remain separate post-deployment checks; this source review
does not claim a platform listing, approval or signed-in conversation result.
