// POSIX shell display only. Programmatic callers should pass argv directly.
export function shellToken(value) {
  const text = String(value);
  if (text.includes("\0")) throw new Error("A shell argument cannot contain NUL.");
  if (/^[A-Za-z0-9_@./:=+,-]+$/.test(text)) return text;
  return `'${text.replaceAll("'", "'\"'\"'")}'`;
}
