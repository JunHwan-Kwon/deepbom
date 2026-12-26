import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { createZipBlob } from "../web/lib/zip.js";

const SKILLS = {
  "deepbom-aibom": ["SKILL.md", "assets/SOURCES.md", "references/field-map.md", "scripts/manifest.mjs", "LICENSE", "NOTICE"],
  "deepbom-claude": ["SKILL.md"],
};

export async function buildSkillArchives(root, dist) {
  for (const [name, names] of Object.entries(SKILLS)) {
    const files = [];
    for (const relative of names) {
      const data = await readFile(path.join(root, "skills", name, relative));
      const destination = path.join(dist, "skills", name, relative);
      await mkdir(path.dirname(destination), { recursive: true });
      await writeFile(destination, data);
      files.push({ name: `${name}/${relative}`, data });
    }
    const blob = createZipBlob(files, { timestamp: new Date(2026, 11, 7) });
    await writeFile(path.join(dist, "skills", `${name}.zip`), Buffer.from(await blob.arrayBuffer()));
  }
}
