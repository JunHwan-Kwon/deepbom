import { SPDX_LICENSE_IDS, SPDX_EXCEPTION_IDS } from './spdx-license-identifiers.js';
import { sha256TextHex } from './sha256-sync.js';

// Validate the SPDX expression grammar and pinned IDs; do not guess licenses
// from arbitrary prose, URLs, unknown LicenseRefs, or partial matches.
export function isSpdxLicenseExpression(text) {
  const tokens = text.match(/\(|\)|[^\s()]+/g) || [];
  if (!tokens.length || tokens.length > 4096) return false;
  let index = 0, depth = 0;
  function primary() {
    if (++depth > 64) throw new Error('expression depth');
    let valid;
    if (tokens[index] === '(') { index++; valid = or(); valid = valid && tokens[index++] === ')'; }
    else {
      const id = tokens[index++];
      valid = SPDX_LICENSE_IDS.has(id) || (id?.endsWith('+') && SPDX_LICENSE_IDS.has(id.slice(0,-1)));
      if (tokens[index] === 'WITH') { index++; valid = valid && SPDX_EXCEPTION_IDS.has(tokens[index++]); }
    }
    depth--; return valid;
  }
  function and() { if (!primary()) return false; while (tokens[index] === 'AND') { index++; if (!primary()) return false; } return true; }
  function or() { if (!and()) return false; while (tokens[index] === 'OR') { index++; if (!and()) return false; } return true; }
  try { return or() && index === tokens.length; } catch { return false; }
}

export function artifactLicenseDeclaration(envelope) {
  const original = envelope?.metadata?.license;
  if (typeof original !== 'string' || !original.trim() || original.trim() === 'NOASSERTION') return {expression:'NOASSERTION', original:original ?? null, status:'not_declared'};
  const normalized = original.trim();
  if (normalized === 'NONE' || isSpdxLicenseExpression(normalized)) return {expression:normalized, original, status:'observed_declaration'};
  const licenseId = `LicenseRef-Artifact-${sha256TextHex(original)}`;
  return {expression:licenseId, original, status:'observed_unmapped_text', extracted:{licenseId, name:'Observed artifact license declaration', extractedText:original, comment:'Text observed in artifact metadata; not a legal conclusion or verified complete license text.'}};
}
