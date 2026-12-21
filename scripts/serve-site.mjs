import { access } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { createStaticTestServer } from "./static-test-server.mjs";

const args = process.argv.slice(2);
if (args.length && !(args.length === 2 && args[0] === "--port")) {
  throw new Error("Usage: npm run serve:dist -- [--port 8788]");
}
const port = args.length ? Number(args[1]) : 8788;
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Port must be between 1 and 65535");
const root = fileURLToPath(new URL("../dist/", import.meta.url));
await access(root).catch(() => { throw new Error("Build the workbench first with npm run build:web"); });
const server = createStaticTestServer(root, { directoryIndexes: true });
server.on("error", error => { console.error(error.message); process.exitCode = 1; });
server.listen(port, "127.0.0.1", () => console.log("DEEPBOM preview: http://127.0.0.1:" + port));
for (const signal of ["SIGINT", "SIGTERM"]) process.once(signal, () => server.close());
