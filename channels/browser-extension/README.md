# DEEPBOM Hugging Face companion (preview)

Load this directory unpacked in a Chromium browser's extensions developer mode. This is a reviewable Manifest V3 package; store listing is a separate publication step.

The extension adds inspection links only on huggingface.co, including blob/resolve files, ExecuTorch .ptd companions and .mlpackage directory handoffs. Publisher base_model metadata already present in the page adds a comparison link with both repositories prefilled. The person selects exact files before download. It requests no history, tabs, cookies, background network or unrelated host permissions. It uses packaged code and never reads model bytes or tokens. Nothing is sent to DEEPBOM until the person follows a link. That navigation sends the selected public repository/file URL, as shown in the address bar. Standard browser/CDN request logs still apply.

A repository grouping or publisher `base_model` declaration is not a reproduced lineage. The extension therefore opens the explicit source-selection/review flow rather than inventing a verified badge or choosing a base file automatically.

Test with SPA navigation between model repositories, file listings and unsupported pages. Disable/uninstall through the browser's extensions settings. Chromium/Edge load-unpacked works; Firefox packaging and store review require their respective developer accounts.
