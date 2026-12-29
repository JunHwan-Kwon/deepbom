# Browser service regression review — 2026-12-29

This change repairs the sample URL regression after removal of the document base,
keeps numerical validation off the UI thread, and unifies the deployed page shell.
It does not change conversion verdict thresholds or relax the evidence contracts.

- Local sample fetches resolve through `browserAssetUrl`. The deployment browser
  check runs all 11 examples and repeats the three affected home chips on `/medical`.
- Preprocessing inverse lookup is cached per reconstruction, preserving the
  existing exact pixel selection and tie handling. Independent input, preprocessing,
  accumulator and requantization checks run in a Worker when their panels are opened.
  Hidden research panels render on demand. Tamper rejection remains enabled.
- Comparison preparation reports its stages. The browser uses the existing bundled
  lineage Worker. Numerical WASM initialization is retained for the shared exact
  arithmetic boundary, including ONNX.
  Cross-format pairs disclose their correspondence limits; supported pairs are not
  rejected merely because their containers differ. BOM export has a disabled busy state.
- Report Markdown is rendered as text-only structured DOM, with lazy details.
  The fresh-profile CPU assumption is Cortex-A55; explicit saved targets are retained.
  Core ML's summary requests target execution evidence instead of suggesting XNNPACK.
- The five main result tabs preserve their viewport position and name controlled panels.
  Smooth scrolling respects reduced motion. Layout-width progress transitions and
  decorative animations are disabled appropriately.
- The globe has a bounded introductory rotation, then pauses. Dragging, selection,
  keyboard navigation and explicitly resumed motion remain available. Inner label
  measurement uses the same font as rendering, with more collision clearance.
- Deployed HTML, including generated model pages, contains the same ordered navigation
  before JavaScript runs. The map and search status reserve loading space.
- Fonts are self-hosted under the SIL OFL. `web/fonts/sources.json` records pinned
  upstream identities and the Inter subset recipe; `scripts/subset-interface-fonts.py`
  reproduces the subset from the verified upstream file.
- The showcase ONNX pair was rerun with the integrity-verified published npm 2.9.4
  bundle. Its receipt, two separately captured interface contracts and session record
  bind actual analyzer/build/rulepack identities. HTML and one-page PDF retain the
  70 unresolved reference Clip bounds instead of presenting full-reference coverage.

The source budgets add 16 KiB runtime, 8 KiB verification, 8 KiB tooling and 192 KiB
for documentation/immutable compatibility evidence. Per-file, startup and total
196 MiB deployment limits remain unchanged. Inter subsetting keeps the artifact
inside the existing deployment limit.

PyPI remains an external release blocker: rerunning the existing 2.9.4 publishing
job fails with the same project 10 GB storage quota. The five absent platform wheels
have not been claimed as published, and historical distributions were not deleted.
The offline bundled Skill remains the independent installation path.

Browser checks cover Chromium at 390 and 1440 pixels, light/dark modes, sample
analysis, live Worker verification, local comparison/export and navigation.
Actual iOS hardware and in-conversation ChatGPT/Claude host sessions are separate
acceptance environments; local protocol tests do not establish those host results.

Measured Chromium checks: 14 sample loads passed, the 131-check deployment gate
passed, and idle map mutation counts were zero after the introductory rotation.
The public MobileNet pair prepared in about 13 seconds with unchanged receipt
hashes. EfficientDet completed in 23.6 seconds locally; its longest main-thread
task was still 2.1 seconds. This remains a performance limitation, not a claim of
fully nonblocking analysis. Production timings depend on the client device.
