import { validatePackageMemberName } from "./report-utils.js";

export function createZipBlob(files, { timestamp = new Date() } = {}) {
  const encoder = new TextEncoder(), decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  if (Array.isArray(files) && files.length > 0xfffe) throw new Error("ZIP32 supports at most 65534 members; split this export.");
  const chunks = [];
  const central = [];
  let offset = 0, centralLength = 0;
  const seen = new Set(), seenCaseFolded = new Set();
  const zip32Limit = 0xffffffff;
  const { dosDate, dosTime } = zipDosDateTime(timestamp);

  for (const file of files) {
    if (central.length >= 0xfffe) throw new Error("ZIP32 supports at most 65534 members; split this export.");
    const name = validatePackageMemberName(file.name, seen, seenCaseFolded);
    const nameBytes = encoder.encode(name);
    if (decoder.decode(nameBytes) !== name) throw new Error("ZIP member name contains invalid Unicode.");
    if (nameBytes.length > 0xffff) throw new Error("ZIP member name exceeds 65535 UTF-8 bytes.");
    seen.add(name); seenCaseFolded.add(name.toLocaleLowerCase("en-US"));
    const data = file.data instanceof Uint8Array ? file.data : encoder.encode(String(file.data ?? ""));
    centralLength += 46 + nameBytes.length;
    if (data.length >= zip32Limit || offset + 30 + nameBytes.length + data.length + centralLength + 22 >= zip32Limit) {
      throw new Error("ZIP32 size limit exceeded; split this export.");
    }
    const crc = crc32(data);
    const localHeader = new Uint8Array(30 + nameBytes.length);
    const localView = new DataView(localHeader.buffer);
    localView.setUint32(0, 0x04034b50, true);
    localView.setUint16(4, 20, true);
    localView.setUint16(6, 0x0800, true);
    localView.setUint16(8, 0, true);
    localView.setUint16(10, dosTime, true);
    localView.setUint16(12, dosDate, true);
    localView.setUint32(14, crc, true);
    localView.setUint32(18, data.length, true);
    localView.setUint32(22, data.length, true);
    localView.setUint16(26, nameBytes.length, true);
    localHeader.set(nameBytes, 30);
    chunks.push(localHeader, data);
    central.push({ nameBytes, crc, size: data.length, offset, dosDate, dosTime });
    offset += localHeader.length + data.length;
  }

  const centralStart = offset;
  for (const entry of central) {
    const header = new Uint8Array(46 + entry.nameBytes.length);
    const view = new DataView(header.buffer);
    view.setUint32(0, 0x02014b50, true);
    view.setUint16(4, 20, true);
    view.setUint16(6, 20, true);
    view.setUint16(8, 0x0800, true);
    view.setUint16(10, 0, true);
    view.setUint16(12, entry.dosTime, true);
    view.setUint16(14, entry.dosDate, true);
    view.setUint32(16, entry.crc, true);
    view.setUint32(20, entry.size, true);
    view.setUint32(24, entry.size, true);
    view.setUint16(28, entry.nameBytes.length, true);
    view.setUint32(42, entry.offset, true);
    header.set(entry.nameBytes, 46);
    chunks.push(header);
    offset += header.length;
  }

  const centralSize = offset - centralStart;
  if (offset + 22 >= zip32Limit) throw new Error("ZIP32 size limit exceeded; split this export.");
  const end = new Uint8Array(22);
  const endView = new DataView(end.buffer);
  endView.setUint32(0, 0x06054b50, true);
  endView.setUint16(8, central.length, true);
  endView.setUint16(10, central.length, true);
  endView.setUint32(12, centralSize, true);
  endView.setUint32(16, centralStart, true);
  chunks.push(end);
  return new Blob(chunks, { type: "application/zip" });
}

function zipDosDateTime(date) {
  if (!(date instanceof Date) || !Number.isFinite(date.getTime())) throw new Error("ZIP timestamp must be a valid Date.");
  // DOS timestamps have no representation outside 1980..2107.
  if (date.getFullYear() < 1980) date = new Date(1980, 0, 1);
  if (date.getFullYear() > 2107) date = new Date(2107, 11, 31, 23, 59, 58);
  const year = date.getFullYear();
  const dosDate = ((year - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const dosTime = (date.getHours() << 11) | (date.getMinutes() << 5) | Math.floor(date.getSeconds() / 2);
  return { dosDate, dosTime };
}

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let crc = i;
    for (let j = 0; j < 8; j++) {
      crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
    }
    table[i] = crc >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc = CRC32_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
