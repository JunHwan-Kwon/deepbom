import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile, stat, mkdtemp, rm} from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {createHash} from 'node:crypto';
import {parse as parseYaml} from 'yaml';
import {DOCUMENTATION_PAGES as pages} from '../web/guides/docs-catalog.js';
import {buildDocumentation} from './build-documentation.mjs';

const root = process.cwd(), temp = await mkdtemp(path.join(os.tmpdir(), 'deepbom-docs-'));
const digest = value => createHash('sha256').update(value).digest('hex');
const origin = 'https://deepbom.org';
let linkCount = 0;
try {
  execFileSync(process.execPath, ['scripts/generate-inspection-reference.mjs','--check'], {stdio:'inherit'});
  const pkg = JSON.parse(await readFile('package.json','utf8'));
  await buildDocumentation({root, dist:temp, packageVersion:pkg.version, buildMetadata:{bundleContentSha256:digest(await readFile('web/guides/docs-catalog.js'))}});
  const source = JSON.parse(await readFile(path.join(temp,'guides/sources.json'),'utf8'));
  const search = JSON.parse(await readFile(path.join(temp,'guides/search-index.json'),'utf8'));
  const documents = new Map();
  assert.equal(new Set(pages.map(row=>row.path)).size,pages.length);
  for (const row of pages) {
    const html = await readFile(path.join(temp,row.path,'index.html'),'utf8');
    documents.set(row.path,html);
    assert.equal([...html.matchAll(/<main\b/g)].length,1,row.path);
    assert.equal([...html.matchAll(/<h1\b/g)].length,1,row.path);
    const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match=>match[1]);
    assert.equal(new Set(ids).size,ids.length,`Duplicate anchor: ${row.path}`);
    assert(html.includes(`href="${row.path}" aria-current="page"`));
    assert(search.records.some(record=>record.url.split('#')[0]===row.path));
    const record = source.pages.find(record=>record.path===row.path);
    assert.equal(record.sha256,digest(await readFile(record.source)));
  }
  for (const [from,html] of documents) {
    for (const [,href] of html.matchAll(/<(?:a|link)\b[^>]*\bhref="([^"]+)"/g)) {
      const url = new URL(href.replaceAll('&amp;','&'),origin+from);
      if (url.origin===origin && url.pathname.startsWith('/guides/')) {
        const target = documents.get(url.pathname);
        if (target) {
          if (url.hash) assert([...target.matchAll(/\bid="([^"]+)"/g)].some(match=>match[1]===decodeURIComponent(url.hash.slice(1))),`Missing anchor: ${from} -> ${href}`);
        } else if (!['/guides/sources.json','/guides/search-index.json'].includes(url.pathname)) {
          const file = path.resolve('web'+decodeURIComponent(url.pathname));
          assert(file.startsWith(path.resolve('web/guides')+path.sep),'Guide path escapes source');
          assert((await stat(file)).isFile(),`Missing guide resource: ${href}`);
        }
        linkCount++;
      } else if (url.hostname==='github.com' && url.pathname.startsWith('/JunHwan-Kwon/deepbom/blob/main/')) {
        const file = decodeURIComponent(url.pathname.slice('/JunHwan-Kwon/deepbom/blob/main/'.length));
        assert(!file.split('/').includes('..'));
        assert((await stat(file)).isFile(),`Missing public source: ${href}`);
        linkCount++;
      }
    }
  }
  for (const name of ['bug_report','coverage_request','documentation']) {
    const form = parseYaml(await readFile(`.github/ISSUE_TEMPLATE/${name}.yml`,'utf8'));
    assert(form.name && form.description && Array.isArray(form.body));
    const fields = form.body.filter(row=>row.type!=='markdown');
    assert.equal(new Set(fields.map(row=>row.id)).size,fields.length);
    assert(fields.every(row=>row.id && row.attributes?.label));
    assert(fields.some(row=>row.validations?.required));
  }
  const workflow = parseYaml(await readFile('.github/workflows/project-docs.yml','utf8'));
  assert.equal(workflow.permissions.contents,'read');
  assert(workflow.on.pull_request && workflow.on.push && 'workflow_dispatch' in workflow.on);
  assert(!('pull_request_target' in workflow.on));
  const steps=workflow.jobs.documentation.steps;
  assert(steps.some(step=>step.run==='npm run check:project'));
  assert(steps.some(step=>step.run?.includes('npm run check:expected-output')));
  const ownership = await readFile('.github/CODEOWNERS','utf8');
  assert(/^\* @JunHwan-Kwon$/m.test(ownership));
  const allowed = new Set((await readFile('config/public-source-files.v1.txt','utf8')).trim().split(/\r?\n/));
  for (const file of ['config/inspection-reference.mjs','scripts/generate-inspection-reference.mjs','scripts/check-project-docs.mjs','docs/PROJECT_MAINTENANCE.md','.github/workflows/project-docs.yml','.github/PULL_REQUEST_TEMPLATE.md','.github/CODEOWNERS',...['config','bug_report','coverage_request','documentation'].map(name=>`.github/ISSUE_TEMPLATE/${name}.yml`),...pages.map(row=>`web${row.path}index.html`),'web/guides/inspectors/catalog.json']) assert(allowed.has(file),`Missing reviewed public source member: ${file}`);
  console.log(JSON.stringify({status:'passed',pages:pages.length,searchSections:search.records.length,localLinks:linkCount,issueForms:3,generatedInspectionReference:true,scope:'Documentation and contract wiring; format regressions run separately.'}));
} finally {await rm(temp,{recursive:true,force:true});}
