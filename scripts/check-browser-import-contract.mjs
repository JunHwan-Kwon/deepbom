import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { parse } from "acorn";
import { normalizePath } from "./path-utils.mjs";
import { collectFileSizes } from "./size-utils.mjs";

const errors = [];
const exportCache = new Map();
let checkedImports = 0;
let checkedUsage = 0;

const files = (await collectFileSizes("web", { relativeRoot: "." }))
  .map((file) => file.path)
  .filter((file) => file.endsWith(".js"))
  .filter((file) => !file.includes("/protected/deepbom/pkg/"));

for (const file of files) {
  const source = readFileSync(file, "utf8");
  const imports = staticImports(source);
  const body = sourceWithoutStaticImports(source, imports);
  for (const item of parseStaticImports(imports)) {
    for (const localName of item.localNames) {
      checkedUsage++;
      if (!identifierUsed(body, localName)) {
        errors.push(`${file}: imports ${localName} from ${item.specifier}, but does not use it.`);
      }
    }

    const resolved = normalizePath(path.join(path.dirname(file), item.specifier));
    if (!isLocalManagedImport(item.specifier, resolved)) {
      continue;
    }
    if (!existsSync(resolved)) {
      errors.push(`${file}: local import target is missing: ${item.specifier}`);
      continue;
    }
    const exports = exportedNames(resolved);
    for (const name of item.names) {
      checkedImports++;
      if (!exports.has(name)) {
        errors.push(`${file}: imports ${name} from ${item.specifier}, but ${resolved} does not export it.`);
      }
    }
  }
}

if (errors.length) {
  console.error("Browser import contract check failed:");
  console.error(errors.join("\n"));
  process.exit(1);
}

console.log(`Browser import contract check passed (${checkedImports} named/default exports and ${checkedUsage} local import usages checked across ${files.length} files).`);

function staticImports(source) {
  return parse(source, { ecmaVersion: "latest", sourceType: "module" }).body
    .filter((node) => node.type === "ImportDeclaration");
}

function parseStaticImports(imports) {
  return imports.map((node) => ({
    specifier: node.source.value,
    names: node.specifiers.flatMap((item) => item.type === "ImportNamespaceSpecifier" ? []
      : [item.type === "ImportDefaultSpecifier" ? "default" : (item.imported.name ?? item.imported.value)]),
    localNames: node.specifiers.map((item) => item.local.name),
  }));
}

function isLocalManagedImport(specifier, resolved) {
  return specifier.startsWith(".") && /^(web|pkg)\//.test(resolved);
}

function exportedNames(file) {
  if (exportCache.has(file)) return exportCache.get(file);
  const source = readFileSync(file, "utf8");
  const names = new Set();

  for (const match of source.matchAll(/export\s+(?:(?:async\s+)?function|const|let|var|class)\s+([a-zA-Z_$][\w$]*)/g)) {
    names.add(match[1]);
  }
  for (const match of source.matchAll(/export\s*\{([\s\S]*?)\}/g)) {
    for (const item of match[1].split(",")) {
      const part = item.trim();
      if (!part) continue;
      const pieces = part.split(/\s+as\s+/).map((value) => value.trim());
      names.add(pieces[1] || pieces[0]);
    }
  }
  if (/export\s+default\b/.test(source)) {
    names.add("default");
  }

  exportCache.set(file, names);
  return names;
}

function sourceWithoutStaticImports(source, imports) {
  for (const node of imports.toReversed()) {
    source = source.slice(0, node.start) + source.slice(node.end);
  }
  return source;
}

function identifierUsed(source, name) {
  return new RegExp(`\\b${escapeRegExp(name)}\\b`).test(source);
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
