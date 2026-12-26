import { mkdir, readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import { createZipBlob } from "../web/lib/zip.js";

export const CONVERSATION_SKILL = "deepbom-model-evidence";
const SKILLS = {
  "deepbom-aibom": ["SKILL.md", "assets/SOURCES.md", "references/field-map.md", "scripts/manifest.mjs", "LICENSE", "NOTICE"],
  [CONVERSATION_SKILL]: ["SKILL.md", "LICENSE", "requirements.txt", "references/procedures.md", "scripts/review.py", "examples/fp32.onnx", "examples/int8.onnx", "examples/SOURCES.md"],
};
export async function skillRequirements(root) {
  const published = JSON.parse(await readFile(path.join(root, "release/published-channels.json"), "utf8"));
  const release = JSON.parse(await readFile(path.join(root, "release/python-wheels.json"), "utf8"));
  if (release.version !== published.python || release.wheels.length !== 6 || new Set(release.wheels.map(w=>w.filename)).size !== 6
      || release.wheels.some(w => !/^[a-f0-9]{64}$/.test(w.sha256) || !w.filename.startsWith(`deepbom-${published.python}-`)))
    throw new Error("Publish and verify the complete Python wheel manifest before updating the Skill pin.");
  return ["# Verified release wheels; update release/python-wheels.json with published-channels.json.",
    ...(published.python_find_links ? [`--find-links ${published.python_find_links}`] : []),
    `deepbom==${published.python} ` + release.wheels.map(w => `--hash=sha256:${w.sha256}`).join(" "), ""].join("\n");
}
export async function buildSkillArchives(root, dist) {
  const manifest = [];
  if (await readFile(path.join(root, "skills", CONVERSATION_SKILL, "requirements.txt"), "utf8") !== await skillRequirements(root))
    throw new Error("Skill requirements drift; run scripts/sync-version.mjs.");
  for (const [name, names] of Object.entries(SKILLS)) {
    const files = [], resources = [];
    let frontmatter;
    for (const relative of names) {
      const data = await readFile(path.join(root, "skills", name, relative));
      const destination = path.join(dist, "skills", name, relative);
      await mkdir(path.dirname(destination), { recursive: true });
      await writeFile(destination, data);
      files.push({ name: `${name}/${relative}`, data });
      resources.push({ uri: `skill://${name}/${relative}`, digest: `sha256:${createHash("sha256").update(data).digest("hex")}`, size: data.length });
      if (relative === "SKILL.md" && name === CONVERSATION_SKILL) {
        const match = data.toString().match(/^---\nname: ([a-z0-9-]+)\ndescription: ([^\n]+)\n---/);
        if (!match || match[1] !== name) throw new Error(`Invalid Skill frontmatter: ${name}`);
        frontmatter = { name: match[1], description: match[2] };
      }
    }
    const blob = createZipBlob(files, { timestamp: new Date(2026, 11, 7) });
    const archive = Buffer.from(await blob.arrayBuffer());
    await writeFile(path.join(dist, "skills", `${name}.zip`), archive);
    if (name === CONVERSATION_SKILL) {
      // Old links install the renamed, valid root directory too.
      await writeFile(path.join(dist, "skills", "deepbom-claude.zip"), archive);
      manifest.push({ uri: `skill://${name}/SKILL.md`, frontmatter, resources });
    }
  }
  await writeFile(path.join(dist, "skills", "manifest.json"), JSON.stringify(manifest) + "\n");
}
