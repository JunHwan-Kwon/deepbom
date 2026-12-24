import { spawn } from "node:child_process";
import process from "node:process";

export async function runCommand(command, args, { timeoutMs = 0, killAfterMs = 1000, cwd, env } = {}) {
  for (const [name, value] of Object.entries({ timeoutMs, killAfterMs })) {
    if (!Number.isSafeInteger(value) || value < 0 || value > 2_147_483_647) {
      throw new TypeError(name + " must be an integer between 0 and 2147483647");
    }
  }
  console.log("\n> " + [command, ...args].join(" "));
  let timedOut = false;
  const result = await new Promise((resolve, reject) => {
    const child = spawn(command, args, { stdio: "inherit", shell: false, cwd, env });
    let forceTimer;
    const timer = timeoutMs > 0 ? setTimeout(() => {
      timedOut = true;
      child.kill("SIGTERM");
      forceTimer = setTimeout(() => child.kill("SIGKILL"), killAfterMs);
    }, timeoutMs) : null;
    const cleanup = () => { clearTimeout(timer); clearTimeout(forceTimer); };
    child.once("error", error => { cleanup(); reject(error); });
    child.once("close", (code, signal) => { cleanup(); resolve({ code, signal }); });
  });
  if (timedOut) throw new Error(command + " " + args.join(" ") + " exceeded " + timeoutMs + " ms");
  if (result.code !== 0) {
    throw new Error(command + " " + args.join(" ") + " failed with "
      + (result.signal ? "signal " + result.signal : "exit code " + result.code));
  }
}

export async function runNode(script, args = [], options = {}) {
  await runCommand(process.execPath, [script, ...args], options);
}

export async function runNpm(args, options = {}) {
  const invocation = resolveNpmCommand(args);
  await runCommand(invocation.command, invocation.args, options);
}

export function resolveNpmCommand(args) {
  const npmExecPath = process.env.npm_execpath?.trim();
  if (npmExecPath) return { command: process.execPath, args: [npmExecPath, ...args] };
  if (process.platform === "win32") {
    return { command: process.env.ComSpec || "cmd.exe", args: ["/d", "/s", "/c", "npm.cmd", ...args] };
  }
  return { command: "npm", args };
}

// Only explicitly paired adjacent checks overlap. Await both before propagating failure.
export async function runNodeChecks(checks, parallelPairs = []) {
  for (let i = 0; i < checks.length; i++) {
    const group = [checks[i]];
    if (parallelPairs.some(([a, b]) => a === checks[i] && b === checks[i + 1])) {
      group.push(checks[++i]);
    }
    const results = await Promise.allSettled(group.map(check => {
      const [script, ...args] = check.split(/\s+/);
      return runNode(script, args);
    }));
    const failure = results.find(result => result.status === "rejected");
    if (failure) throw failure.reason;
  }
}
