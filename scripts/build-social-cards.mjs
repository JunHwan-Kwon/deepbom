import { chromium } from 'playwright';
import { readFile,writeFile,copyFile } from 'node:fs/promises';
const font=async name=>(await readFile(`web/fonts/${name}.woff2`)).toString('base64');
const serif=await font('source-serif'),sans=await font('inter');
const browser=await chromium.launch({headless:true});
try {
 const page=await browser.newPage({viewport:{width:1200,height:630},deviceScaleFactor:1});
 for(const [kind,title,subtitle] of [
  ['model-evidence','Model evidence for<br>deployment decisions.','Inspect the artifact. Compare changes. Preserve the evidence.'],
  ['regulatory','Technical evidence<br>for regulatory review.','Identity · Change control · AI BOM · Explicit evidence limits'],
  ['review','A reviewable record<br>of what changed.','File hashes · Comparison procedures · Coverage · Provenance'],
 ]) {
  await page.setContent(`<!doctype html><html><style>@font-face{font-family:Serif;src:url(data:font/woff2;base64,${serif})}@font-face{font-family:Sans;src:url(data:font/woff2;base64,${sans})}*{box-sizing:border-box}body{margin:0;background:#f6f8f4;color:#142720;font-family:Sans}main{height:630px;padding:60px 64px;position:relative;overflow:hidden}.brand{font-size:23px;letter-spacing:.1em;color:#226b58}h1{font:58px/1.12 Serif;margin:56px 0 24px;letter-spacing:-.02em}p{font-size:18px;color:#49645a}.formats{position:absolute;bottom:54px;font-size:15px;letter-spacing:.01em}.url{position:absolute;right:56px;bottom:54px;color:#226b58;font-size:17px}svg{position:absolute;right:38px;top:85px;width:320px;height:400px;opacity:.9}h1,p,.brand{position:relative;z-index:1}</style><main><div class="brand">DEEPBOM</div><svg viewBox="0 0 320 400" aria-hidden="true"><g fill="none" stroke="#b7cfc3"><circle cx="172" cy="202" r="142"/><ellipse cx="172" cy="202" rx="75" ry="142"/><ellipse cx="172" cy="202" rx="142" ry="55"/><path d="M30 202H314M172 60V344M60 108Q205 198 284 296M60 296Q210 200 284 108"/></g><g fill="none" stroke="#26725d" stroke-width="2"><path d="M44 260Q172 120 292 124M44 260Q170 280 275 302M292 124Q232 208 275 302"/></g><g fill="#26725d"><circle cx="44" cy="260" r="8"/><circle cx="292" cy="124" r="8"/><circle cx="275" cy="302" r="8"/></g><circle cx="172" cy="202" r="11" fill="#b38e52"/></svg><h1>${title}</h1><p>${subtitle}</p><div class="formats">ONNX · TFLite · GGUF · SafeTensors · Core ML · ExecuTorch</div><div class="url">deepbom.org</div></main></html>`);
  await page.evaluate(()=>document.fonts.ready);
  await page.screenshot({path:`web/share-${kind}.png`});
 }
 await copyFile('web/share-model-evidence.png','web/og-image.png');
} finally {await browser.close();}
