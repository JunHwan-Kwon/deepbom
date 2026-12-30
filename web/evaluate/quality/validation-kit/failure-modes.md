# Failure modes and selected checks

These are supplier test ideas, not a completed organization risk analysis.

| Failure mode | Supplier activity | Organization completion |
| --- | --- | --- |
| Incorrect agreement | Explicit arithmetic fixture and scope weights pass | Independent values and representative formats |
| Out-of-scope change accepted | Interface and structural block cases | Approved acceptance criteria and operating context |
| Unknown treated as pass | Reference-range incomplete and missing-graph pending | Ensure automation blocks or routes pending for review |
| Wrong file accepted | Expected full SHA-256 mismatch | Independently controlled reference manifest |
| Stale engine | Record installed version, package and runtime hashes | Validate the pinned installation; control updates |
| Parser failure or timeout | Reject execution without a valid result | Availability, retry limits and human fallback |
| Forged evidence | Digests only check content; signatures need separately trusted keys | Signer identity and key policy; protect source artifacts |
| False block | Review negative cases and stated unassessed reasons | Disposition process; do not bypass by treating unknown as pass |

Risk severity, likelihood, acceptability and effectiveness judgments are intentionally not assigned.
