// Locally generated summaries only; hosting is an explicit action elsewhere.
import {downloadText} from './download.js';
const escape=value=>String(value).replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&apos;'}[c]));
export function receiptShareCard(chain){
 const steps=chain.steps||[],lines=steps.slice(0,4).map((s,i)=>`${i+1}. ${s.receipt.baseline.sha256.slice(0,8)} → ${s.receipt.candidate.sha256.slice(0,8)} · ${s.continuity.replaceAll('_',' ')}`);
 return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630"><rect width="1200" height="630" fill="#f4f6ef"/><text x="64" y="96" fill="#254b38" font-family="Georgia,serif" font-size="52">DEEPBOM · Model change evidence</text><text x="64" y="164" fill="#254b38" font-family="sans-serif" font-size="28">${steps.length} supplied steps · ${escape(chain.status.replaceAll('_',' '))}</text>${lines.map((l,i)=>`<text x="64" y="${245+i*54}" fill="#26382e" font-family="monospace" font-size="23">${escape(l)}</text>`).join('')}<text x="64" y="530" fill="#526157" font-family="sans-serif" font-size="22">Identity continuity only. No ancestry, quality or publisher authentication claim.</text><text x="64" y="577" fill="#526157" font-family="monospace" font-size="19">Chain SHA-256 ${escape(chain.chain_sha256)}</text></svg>`;
}
export function downloadReceiptShare(chain){downloadText('deepbom-change-evidence.svg',receiptShareCard(chain),'image/svg+xml');}
