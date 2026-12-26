import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import AdmZip from "adm-zip";
import { buildSkillArchives } from "./build-skill-archives.mjs";

const json = async file => JSON.parse(await readFile(file, "utf8"));
const published = await json("release/published-channels.json");
const marketplace = await json(".claude-plugin/marketplace.json");
const entry = marketplace.plugins.find(plugin => plugin.name === "deepbom");
assert.equal(entry.source, "./channels/claude-code");
const plugin = await json(entry.source + "/.claude-plugin/plugin.json");
assert.equal(plugin.name, entry.name);
const config = await json(entry.source + "/.mcp.json");
assert.deepEqual(config.mcpServers.deepbom, { command: "npx", args: ["-y", `deepbom@${published.npm}`, "mcp"] });
assert((await readFile(entry.source + "/skills/deepbom/SKILL.md", "utf8")).includes("deepbom_capabilities"));
// The Claude Code plugin must not reuse the root ChatGPT attachment connection.
assert.equal((await json(".mcp.json")).mcpServers["deepbom-artifact-evidence"].url, "https://deepbom.org/mcp");
const page = await readFile("web/claude/index.html", "utf8");
assert(page.includes(`/channels-v${published.mcpb}/deepbom-${published.mcpb}.mcpb`));
assert(page.includes(`deepbom==${published.python}`));
if (published.python_find_links) {
  assert.equal(published.python_find_links, `https://github.com/JunHwan-Kwon/deepbom/releases/expanded_assets/python-v${published.python}`);
  for (const file of ["web/claude/index.html", "skills/deepbom-claude/SKILL.md", "web/get-started/index.html", "docs/PUBLIC_README.md"]) {
    assert((await readFile(file, "utf8")).includes(`deepbom==${published.python} --find-links ${published.python_find_links}`), `${file}: Python installation must retain its verified wheel source`);
  }
}
assert(page.includes('href="/skills/deepbom-claude.zip"'));
const output = await mkdtemp(path.join(tmpdir(), "deepbom-skills-"));
try {
  await buildSkillArchives(process.cwd(), output);
  for (const name of ["deepbom-claude", "deepbom-aibom"]) {
    const archive = new AdmZip(path.join(output, "skills", name + ".zip"));
    assert(archive.getEntries().every(entry => entry.entryName.startsWith(name + "/") && !entry.entryName.includes("..")));
    const skill = archive.readAsText(name + "/SKILL.md");
    assert.equal(skill, await readFile(`skills/${name}/SKILL.md`, "utf8"));
    if (name === "deepbom-claude") {
      assert(skill.includes(`deepbom==${published.python}`));
      assert(!skill.includes("verify-deepbom.mjs"), "Python Skill must not require the Node resolver");
      assert.equal(archive.getEntries().length, 1, "Conversation Skill is self-contained");
    }
  }
} finally { await rm(output, { recursive: true, force: true }); }
console.log("Claude delivery passed: installable Skill archives, published pins and isolated local MCP plugin.");
