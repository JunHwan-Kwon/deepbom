# DEEPBOM tool validation starter kit

This kit is a starting point for an organization's validation of its intended use, not certification or a completed validation. It contains a synthetic 2×2 ONNX pair and small authored change fixtures, not a trained or medical model. No inference is performed. The example self-test is from the publishing environment; replace it with your own results.

1. Complete intended-use.md and approve acceptance criteria before execution.
2. Install and pin an approved DEEPBOM release and runtime. Retain package hashes and installation records. The runner uses an already installed CLI and does not install or fetch packages.
3. Run `node run.mjs`. With a checked-out CLI, use `DEEPBOM_CLI=/absolute/path/bin/deepbom.mjs node run.mjs`. Node 20+ is required.
4. Review results/record.json, results/self-test.json and each receipt against expected.json. Review the explicit unassessed reason, not just the exit code.
5. Complete result-record.md, record deviations and obtain your organization's approval. Add representative positive and negative cases for your actual formats and workflows.

The supplied cases exercise installation, numerical consistency/incompleteness, allowed weights, blocked interface/structure changes, unavailable graph evidence and wrong file identity. Read failure-modes.md, field-oracles.md and lifecycle.md before selecting your own acceptance scope. It does not validate all parsers, clinical performance, a device, target execution or your QMS. Revalidate relevant cases after engine, runtime, configuration or intended-use changes. See https://deepbom.org/evaluate/quality/ and SOURCES.md.

For independent field checks, follow field-oracles.md and run field-oracles.py with the separately installed oracle dependencies. The included example-field-oracles.json is limited to seven authored fixtures and 40 field comparisons. Preserve your own execution record, review every unassessed field, and do not extrapolate it to the whole library or your product.
