import {disclosureSafeText} from './release-disclosure.js';
// Word is a readable projection of the same review tables, never a new analysis.
export const REVIEW_SECTION_TITLES={file_checks:'Original-file identity checks',inventory:'Model inventory',module_mapping:'Artifact-bound module declarations',runtime_dependencies:'Declared runtime dependencies',threat_inputs:'Model-path threat review (STRIDE)',facts:'Evidence and source locations',crosswalk:'Standards support mapping',soa:'Statement of applicability (ISO/IEC 42001 Annex A)',risk_inputs:'Risk-management review inputs',disclosure_review:'Release disclosure review',intake:'Supplier intake and SOUP worksheet',review_context:'Organization context notes',evidence_gaps:'Evidence gaps and unassessed scope',annex_iv:'EU AI Act Annex IV technical attachment',ifu_inputs:'Instructions for use: technical inputs',log_fingerprints:'Model identities for runtime logs',scope_policy:'Recorded change-scope assessments',change_record:'Model change records'};
export function wordSourceAliases(record){
 return record.sources.map((s,i)=>({alias:'S'+(i+1),sha256:s.sha256,name:s.name,role:s.schema,scope:s.digest_scope}));
}
export function reviewerWordFiles(record,tables,{text,cell,boundary}){
 const ns='http://schemas.openxmlformats.org/wordprocessingml/2006/main',rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships';
 const xml=s=>'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+s;
 const aliases=wordSourceAliases(record),ids=new Map(aliases.map(s=>[s.sha256,s.alias]));
 for(const [i,a]of record.artifacts.entries())if(!ids.has(a.sha256))ids.set(a.sha256,'A'+(i+1));
 const refs=value=>String(value??'').replace(/[a-f0-9]{64}/g,h=>ids.get(h)||h).replace(/\b(S\d+)\//g,'$1:/');
 const paragraph=(s,style='Normal')=>`<w:p><w:pPr><w:pStyle w:val="${style}"/></w:pPr><w:r><w:t xml:space="preserve">${text(s)}</w:t></w:r></w:p>`;
 const section=landscape=>`<w:sectPr><w:footerReference w:type="default" r:id="footer"/><w:type w:val="nextPage"/><w:pgSz w:w="${landscape?16838:11906}" w:h="${landscape?11906:16838}"${landscape?' w:orient="landscape"':''}/><w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720"/></w:sectPr>`;
 const border=['top','left','bottom','right','insideH','insideV'].map(n=>`<w:${n} w:val="single" w:sz="4" w:color="C8D4CE"/>`).join('');
 function table(rows,{width=15398,shorten=true}={}){
  const cols=rows[0].length,weights=rows[0].map(h=>/Value|Recorded value|Recorded scope|DEEPBOM supplies|Still required|Boundary|Scenario|Fact|Technical observation/.test(h)?2.2:/SHA-256|Information type|Group|Source$/.test(h)?.65:1),total=weights.reduce((a,b)=>a+b,0),widths=weights.map(w=>Math.floor(width*w/total));
  return `<w:tbl><w:tblPr><w:tblW w:w="${width}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblBorders>${border}</w:tblBorders><w:tblCellMar><w:top w:w="65" w:type="dxa"/><w:left w:w="85" w:type="dxa"/><w:bottom w:w="65" w:type="dxa"/><w:right w:w="85" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>${rows[0].map((_,i)=>`<w:gridCol w:w="${widths[i]}"/>`).join('')}</w:tblGrid>${rows.map((row,i)=>`<w:tr>${i===0?'<w:trPr><w:tblHeader/></w:trPr>':''}${row.map((value,j)=>{
   const s=shorten?refs(value):String(value??''),hash=/^[a-f0-9]{64}$/.test(s);
   return `<w:tc><w:tcPr><w:tcW w:w="${widths[j]}" w:type="dxa"/>${i===0?'<w:shd w:fill="EAF2ED"/>':''}</w:tcPr><w:p><w:pPr><w:spacing w:after="30"/><w:wordWrap w:val="0"/></w:pPr><w:r><w:rPr>${i===0?'<w:b/>':''}${hash?'<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="15"/>':'<w:sz w:val="17"/>'}</w:rPr><w:t xml:space="preserve">${cell(s,shorten?360:700)}</w:t></w:r></w:p></w:tc>`;
  }).join('')}</w:tr>`).join('')}</w:tbl>`;
 }
 const contents=[paragraph('DEEPBOM — Model change evidence attachment','Title'),paragraph(`Artifacts: ${record.artifacts.length} · Change receipts: ${record.changes.length} · Scope assessments: ${(record.policies||[]).length}`),paragraph('Record SHA-256: '+record.record_sha256,'Code'),paragraph(record.boundary),paragraph(boundary),paragraph('Contents','Heading1'),'<w:p><w:fldSimple w:instr="TOC \\o &quot;1-2&quot; \\h \\z \\u"><w:r><w:t>Update this table of contents in Word to display page numbers.</w:t></w:r></w:fldSimple></w:p>',paragraph('Source aliases and identities','Heading1'),paragraph('S aliases identify complete canonical JSON content, not the whitespace-dependent byte hash of an uploaded file. A aliases identify model-file bytes. Resolve S1:/path against the preserved source document. The source ZIP and CSV tables retain full evidence; long Word cells are abbreviated.'),table([['Alias','Source file / role','Full SHA-256'],...aliases.map(a=>[a.alias,disclosureSafeText(a.name)+'\n'+a.role,a.sha256]),...record.artifacts.map(a=>[ids.get(a.sha256),disclosureSafeText(a.filename||'Model artifact'),a.sha256])],{width:10466,shorten:false}),`<w:p><w:pPr>${section(false)}</w:pPr></w:p>`];
 for(const [name,originalRows]of Object.entries(tables)){
  let rows=originalRows;
  if(name==='crosswalk')rows=[['Standard and review topic','DEEPBOM supplies','Still required from your organization','Reference source'],...rows.slice(1).map(r=>[r[0]+' · '+r[1]+'\n'+r[2]+' (groups '+r[3]+')',r[4],r[5],r[6]])];
  contents.push(paragraph(REVIEW_SECTION_TITLES[name]||name,'Heading1'));
  if(rows.length===1){contents.push(paragraph('Not recorded in the selected evidence.'));continue;}
  const blank=rows[0].map((_,i)=>i).filter(i=>rows.slice(1).every(row=>row[i]===''));
  const keep=rows[0].map((_,i)=>i).filter(i=>!blank.includes(i));
  contents.push(table(rows.map(row=>keep.map(i=>row[i]))));
  if(blank.length)contents.push(paragraph('Organization completion (blank in the editable worksheets): '+blank.map(i=>rows[0][i]).join('; ')+'.'));
 }
 contents.push(paragraph('Organization review and approval','Heading1'),paragraph('Reviewer: __________________    Date: __________________    Approval reference: __________________'),section(true));
 return [
 ['[Content_Types].xml',xml('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/><Override PartName="/word/footer.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')],
 ['_rels/.rels',xml(`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="document" Type="${rel}/officeDocument" Target="word/document.xml"/></Relationships>`)],
 ['word/document.xml',xml(`<w:document xmlns:w="${ns}" xmlns:r="${rel}"><w:body>${contents.join('')}</w:body></w:document>`)],
 ['word/_rels/document.xml.rels',xml(`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${['styles','settings','footer'].map(n=>`<Relationship Id="${n}" Type="${rel}/${n}" Target="${n}.xml"/>`).join('')}</Relationships>`)],
 ['word/styles.xml',xml(`<w:styles xmlns:w="${ns}"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="19"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="90" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>${[['Title','Title',32],['Heading1','heading 1',26],['Heading2','heading 2',22]].map(([id,name,size],i)=>`<w:style w:type="paragraph" w:styleId="${id}"><w:name w:val="${name}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="180" w:after="90"/>${i?`<w:outlineLvl w:val="${i-1}"/>`:''}</w:pPr><w:rPr><w:b/><w:color w:val="174D3D"/><w:sz w:val="${size}"/></w:rPr></w:style>`).join('')}<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="15"/></w:rPr></w:style></w:styles>`)],
 ['word/settings.xml',xml(`<w:settings xmlns:w="${ns}"><w:updateFields w:val="true"/></w:settings>`)],
 ['word/footer.xml',xml(`<w:ftr xmlns:w="${ns}"><w:p><w:r><w:t>DEEPBOM · Technical evidence attachment · </w:t></w:r><w:fldSimple w:instr="PAGE"/></w:p></w:ftr>`)],
 ];
}
