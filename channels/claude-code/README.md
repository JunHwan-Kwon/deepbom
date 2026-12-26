# DEEPBOM for Claude Code

Inspect one model or compare a reference and deployment artifact with a Skill
and local MCP tools. Requires Node.js 20+ and access to npm for the first launch.

```text
/plugin install deepbom --marketplace JunHwan-Kwon/deepbom
```

Use `/mcp` to check the server. Start Claude Code in a dedicated model project;
its working directory is the default allowed root. Older clients can first run
`/plugin marketplace add JunHwan-Kwon/deepbom`, then `/plugin install deepbom@deepbom`.

## Privacy

Model bytes remain on the machine running Claude Code. Tool results, including
hashes, tensor names and findings, are sent to Claude. Do not use the plugin if
those facts must also remain private; use the standalone CLI instead.

The claude.ai attachment Skill is a separate Python workflow in Anthropic's
conversation workspace. [Setup, limitations and support](https://deepbom.org/claude/).
[Privacy policy](https://deepbom.org/privacy). This package is not proof of
Anthropic directory approval. Static evidence is not an accuracy or compliance verdict.
