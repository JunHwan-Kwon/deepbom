import { chromium } from 'playwright';
import { readFile,writeFile,copyFile } from 'node:fs/promises';
const font=async name=>(await readFile(`web/fonts/${name}.woff2`)).toString('base64');
const serif=await font('source-serif'),sans=await font('inter');
const browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1200,height:630},deviceScaleFactor:1});
 for(const [kind,title,subtitle] of [
  ['model-evidence','What changed between<br>the model you validated<br>and the one you ship?','Interfaces · Structure · Weights · Metadata'],
  ['compare','Compare two model files.<br>Keep the change receipt.','Interfaces · Structure · Weights · Explicit coverage'],
  ['lineage','Every model change,<br>linked by evidence.','File identities · Receipt continuity · Declared relationships'],
  ['receipt','Open the receipt.<br>Check the evidence.','Content digests · Original files · Policies · Review documents'],
  ['request','Inspect a public model.<br>Contribute with consent.','Browser analysis · Public sources · Reproduction stages'],
  ['regulatory','Technical evidence<br>for regulatory review.','Identity · Change control · AI BOM · Explicit evidence limits'],
  ['review','A reviewable record<br>of what changed.','File hashes · Comparison procedures · Coverage · Provenance'],
 ]) {
  await page.setContent(`<!doctype html><html><style>@font-face{font-family:Serif;src:url(data:font/woff2;base64,${serif})}@font-face{font-family:Sans;src:url(data:font/woff2;base64,${sans})}*{box-sizing:border-box}body{margin:0;background:#f6f8f4;color:#142720;font-family:Sans}main{height:630px;padding:60px 64px;position:relative;overflow:hidden}.brand{font-size:23px;letter-spacing:.1em;color:#226b58}h1{font:48px/1.16 Serif;margin:56px 0 24px;letter-spacing:-.02em;max-width:780px}p{font-size:18px;color:#49645a}.formats{position:absolute;bottom:54px;font-size:15px;letter-spacing:.01em}.url{position:absolute;right:56px;bottom:54px;color:#226b58;font-size:17px}svg{position:absolute;right:38px;top:85px;width:320px;height:400px;opacity:.9}h1,p,.brand{position:relative;z-index:1}</style><main><div class="brand">DEEPBOM</div><svg viewBox="0 0 320 400" aria-hidden="true"><g font-family="Sans" font-size="13" fill="#49645a"><text x="24" y="95">Validated</text><text x="208" y="95">Shipped</text></g><g fill="none" stroke="#b7cfc3" stroke-width="2"><rect x="10" y="113" width="104" height="218" rx="14"/><rect x="196" y="113" width="104" height="218" rx="14"/><path d="M62 143V301M248 143V301"/></g><g fill="none" stroke="#26725d" stroke-width="2"><path d="M75 151C135 151 174 151 235 151M75 221C135 221 174 221 235 221M75 291C135 291 174 291 235 291"/></g><g fill="#26725d"><circle cx="62" cy="151" r="11"/><circle cx="62" cy="221" r="11"/><circle cx="62" cy="291" r="11"/><circle cx="248" cy="151" r="11"/></g><g fill="#b38e52"><circle cx="248" cy="221" r="11"/><circle cx="248" cy="291" r="11"/></g><g font-family="Sans" font-size="11" fill="#49645a"><text x="131" y="139">retained</text><text x="131" y="209">changed</text><text x="131" y="279">changed</text></g></svg><h1>${title}</h1><p>${subtitle}</p><div class="formats">ONNX · TFLite · GGUF · SafeTensors · Core ML · ExecuTorch</div><div class="url">deepbom.org</div></main></html>`);
  await page.evaluate(()=>document.fonts.ready);
  await page.screenshot({path:`web/share-${kind}.png`});
 }
 await copyFile('web/share-model-evidence.png','web/og-image.png');
} finally {await browser.close();}
