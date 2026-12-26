import { safeStem } from "./format.js";

export function artifactFilename(baseFilename, suffix) {
  return `${safeStem(baseFilename || "model")}_${suffix}`;
}

export function downloadText(filename, text, type) {
  const blob = new Blob([text], { type });
  downloadBlob(filename, blob);
}

export async function downloadTextArtifact({
  artifact,
  buildText,
  getFilename,
  isReady = () => true,
  ensureAllowed = async () => true,
  ensureHash = async () => {},
  observePreparation = () => () => {},
}) {
  if (!artifact || !buildText || !getFilename || !isReady(artifact)) return false;
  const onPrepared = observePreparation();
  if (!(await ensureAllowed(artifact))) return false;
  if (artifact.ensureHash) await ensureHash();
  downloadText(getFilename(artifact.suffix), await buildText(), artifact.type);
  onPrepared(artifact);
  return true;
}

export function registerTextExport(button, artifact, buildText, options = {}) {
  if (!button) return;
  button.addEventListener("click", async () => {
    await downloadTextArtifact({ artifact, buildText, ...options });
  });
}

export function downloadBlob(filename, blob, doc = document) {
  const url = URL.createObjectURL(blob);
  const link = doc.createElement("a");
  link.href = url;
  link.download = filename;
  doc.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
