import { existsSync } from "node:fs";

const DEFAULT_WINDOWS_CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";

export function chromiumLaunchOptions(options = {}, playwrightExecutablePath = "") {
  const configuredPath = String(
    process.env.DEEPBOM_CHROME_EXECUTABLE
      || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH
      || "",
  ).trim();
  if (configuredPath && !existsSync(configuredPath)) {
    throw new Error(`Configured Chromium executable does not exist: ${configuredPath}`);
  }
  const pinnedPath = String(playwrightExecutablePath || "").trim();
  const executablePath = configuredPath
    || (pinnedPath && existsSync(pinnedPath) ? pinnedPath : "")
    || (process.platform === "win32" && existsSync(DEFAULT_WINDOWS_CHROME) ? DEFAULT_WINDOWS_CHROME : "");
  return executablePath ? { ...options, executablePath } : { ...options };
}

export function launchChromium(chromium, options = {}) {
  return chromium.launch(chromiumLaunchOptions(
    { headless: true, ...options },
    chromium.executablePath(),
  ));
}

export function waitForAnimationFrames(page, frameCount = 2) {
  return page.evaluate(async frames => {
    for (let i = 0; i < Math.max(1, Number(frames) || 1); i++) await new Promise(requestAnimationFrame);
  }, frameCount);
}

// Follow the same visible topic control at desktop and phone widths.
export async function selectAnalysisTopic(page, topic) {
  const selector = page.locator("#analysisTopic");
  if (!await selector.isVisible()) await page.locator('[data-workflow-step="audit"]').click();
  await selector.selectOption(topic);
}

export async function browserTestSite(url) {
  if (url) return {url, close:async()=>{}};
  const {createStaticTestServer} = await import("./static-test-server.mjs");
  const server = createStaticTestServer("dist", {directoryIndexes:true});
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  return {url:`http://127.0.0.1:${server.address().port}`, close:()=>new Promise(resolve=>server.close(resolve))};
}
