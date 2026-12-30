# Observe an upstream model revision

```sh
node integrations/huggingface/watch-model.mjs owner/model --output initial.json
node integrations/huggingface/watch-model.mjs owner/model --previous initial.json --output next.json
```

This opt-in local/CI observer reuses the browser's bounded HF metadata discovery. It records the repository revision, publisher-declared license and supported file metadata, and identifies changes relative to the supplied snapshot. It sends no model, token or conversation to DEEPBOM. Use an unpinned branch such as `main` to observe branch changes, or pin a commit for reproducible acquisition. Public ungated repositories only.

Keep snapshots under your controlled retention policy and schedule this command in your own CI if needed. It does not create a subscription or send alerts. An HTTP failure is an unavailable observation; investigate it rather than declaring the repository deleted/private. LFS metadata is not independent reproduction or a locally computed full-file digest. License changes require your own review.

After a revision change, acquire the selected files, compare the exact previous and candidate artifacts, and retain the receipt and scope-policy result. This is supply-chain input to maintenance; it is not clinical performance monitoring or a backdoor detector. Use the [registry integration](../registry/README.md) to attach a receipt explicitly.
