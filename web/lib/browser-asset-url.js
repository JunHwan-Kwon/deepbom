export function browserAssetUrl(browserPath, moduleRelativePath, moduleUrl) {
  // Bundles receive an asset root relative to each emitted chunk. Source modules
  // resolve from their caller; neither path depends on the current document URL.
  if (typeof __DEEPBOM_BROWSER_ASSET_ROOT__ === "string") {
    return new URL(browserPath, new URL(__DEEPBOM_BROWSER_ASSET_ROOT__, import.meta.url));
  }
  return new URL(moduleRelativePath, moduleUrl);
}
