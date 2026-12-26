import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import AdmZip from "adm-zip";
import { analyzeOnnxModel } from "../web/onnx.js";
import { verifyWeightLineage } from "../web/lib/weight-lineage.js";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { comparisonProcedurePlan } from "../web/lib/comparison-procedures.js";
import { buildSkillArchives } from "./build-skill-archives.mjs";

const json = async file => JSON.parse(await readFile(file, "utf8"));
const published = await json("release/published-channels.json");
const marketplace = await json(".claude-plugin/marketplace.json");
const entry = marketplace.plugins.find(plugin => plugin.name === "deepbom");
assert.equal(entry.source, "./channels/claude-code");
const plugin = await json(entry.source + "/.claude-plugin/plugin.json");
assert.equal(plugin.name, entry.name);
const config = await json(entry.source + "/.mcp.json");
assert.deepEqual(config.mcpServers.deepbom, { command: "npx", args: ["-y", `deepbom@${published.npm}`, "mcp"] });
assert((await readFile(entry.source + "/skills/deepbom/SKILL.md", "utf8")).includes("deepbom_capabilities"));
// The Claude Code plugin must not reuse the root ChatGPT attachment connection.
assert.equal((await json(".mcp.json")).mcpServers["deepbom-artifact-evidence"].url, "https://deepbom.org/mcp");
const page = await readFile("web/claude/index.html", "utf8");
assert(page.includes(`/channels-v${published.mcpb}/deepbom-${published.mcpb}.mcpb`));
assert(page.includes(`deepbom==${published.python}`));
if (published.python_find_links) {
  assert.equal(published.python_find_links, `https://github.com/JunHwan-Kwon/deepbom/releases/expanded_assets/python-v${published.python}`);
  for (const file of ["web/claude/index.html", "web/get-started/index.html", "docs/PUBLIC_README.md"]) {
    assert((await readFile(file, "utf8")).includes(`deepbom==${published.python} --find-links ${published.python_find_links}`), `${file}: Python installation must retain its verified wheel source`);
  }
}
assert(page.includes('href="/skills/deepbom-model-evidence.zip"'));
const output = await mkdtemp(path.join(tmpdir(), "deepbom-skills-"));
try {
  await buildSkillArchives(process.cwd(), output);
  for (const name of ["deepbom-model-evidence", "deepbom-aibom"]) {
    const archive = new AdmZip(path.join(output, "skills", name + ".zip"));
    assert(archive.getEntries().every(entry => entry.entryName.startsWith(name + "/") && !entry.entryName.includes("..")));
    const skill = archive.readAsText(name + "/SKILL.md");
    assert.equal(skill, await readFile(`skills/${name}/SKILL.md`, "utf8"));
    if (name === "deepbom-model-evidence") {
      assert(skill.includes(`deepbom==${published.python}`));
      assert(!skill.includes("verify-deepbom.mjs"), "Python Skill must not require the Node resolver");
      assert.equal(archive.getEntries().filter(e=>e.entryName.endsWith('/SKILL.md')).length,1);
      assert(archive.getEntries().reduce((n,e)=>n+e.header.size,0)<30*1024*1024);
      assert(archive.readAsText(name+'/requirements.txt').includes('--hash=sha256:'));
      assert(skill.includes('/mnt/user-data/outputs') && skill.includes('externally-managed-environment'));
      const procedures=archive.readAsText(name+'/references/procedures.md');
      const cases=[
        [{format:'onnx'},{format:'onnx',tensors:[{dtype:'INT8'}]}],
        [{format:'gguf'},{format:'gguf',tensors:[{dtype:'Q4_K'}]}],
        [{format:'safetensors',tensors:[{dtype:'BF16',shape:[256,256]}]},
         {format:'safetensors',tensors:[{name:'w',dtype:'F8_E4M3',shape:[256,256]},
          {name:'w_scale',dtype:'BF16',shape:[256,1]}, {name:'w_scale_inv',dtype:'BF16',shape:[2,2]}]}],
        [{format:'onnx'},{format:'gguf',tensors:[{dtype:'Q4_K'}]}],
      ];
      for(const pair of cases)for(const method of comparisonProcedurePlan(...pair).methods)
        assert(procedures.includes('`'+method+'`'),`Skill lacks web procedure ${method}`);
      const [a,b]=['fp32','int8'].map(n=>archive.readFile(name+'/examples/'+n+'.onnx'));
      const receipt=await verifyWeightLineage({baselineSource:a,candidateSource:b,
        baselineAnalysis:analyzeOnnxModel(a,'fp32.onnx'),candidateAnalysis:analyzeOnnxModel(b,'int8.onnx')});
      assert.equal(receipt.status,'consistent');assert.equal(receipt.coverage.compared_values,'4');
      assert.deepEqual(await readFile(path.join(output,'skills/deepbom-claude.zip')),await readFile(path.join(output,'skills',name+'.zip')));

    }
  }
  // Public exports intentionally omit the hosted Worker; keep ZIP/plugin checks portable.
  if (existsSync("worker/claude-mcp.js")) {
    const { routeClaudeMcp } = await import("../worker/claude-mcp.js");
    const ASSETS={fetch:async request=>{
      try{return new Response(await readFile(path.join(output,new URL(request.url).pathname)));}
      catch{return new Response('Missing',{status:404});}
    }};
    let id=0;
    async function rpc(method,params={},headers={}){
      return routeClaudeMcp(new Request('https://deepbom.org/mcp/claude',{
        method:'POST',headers:{'content-type':'application/json','mcp-protocol-version':'2026-07-28',
          'mcp-method':method,...(['tools/call','resources/read'].includes(method)?{'mcp-name':params.name??params.uri}:{}),...headers},
        body:JSON.stringify({jsonrpc:'2.0',id:++id,method,params:{...params,_meta:{
          'io.modelcontextprotocol/protocolVersion':'2026-07-28',
          'io.modelcontextprotocol/clientInfo':{name:'skill-check',version:'1'},
          'io.modelcontextprotocol/clientCapabilities':{}}}})
      }),{ASSETS});
    }
    const discover=(await (await rpc('server/discover')).json()).result;
    assert.deepEqual(discover.capabilities.extensions,{'io.modelcontextprotocol/skills':{}});
    const {skills}= (await (await rpc('skills/list')).json()).result;
    assert.equal(skills.length,1);
    const skill=skills[0];
    assert.equal(skill.frontmatter.name,'deepbom-model-evidence');
    assert.deepEqual((await (await rpc('skills/get',{uri:skill.uri})).json()).result.skill,skill);
    for(const entry of skill.resources){
      const {result}=await (await rpc('resources/read',{uri:entry.uri})).json();
      const c=result.contents[0], bytes=c.blob?Buffer.from(c.blob,'base64'):Buffer.from(c.text);
      assert.equal(bytes.length,entry.size);
      assert.equal('sha256:'+createHash('sha256').update(bytes).digest('hex'),entry.digest);
      assert.equal(result.cacheScope,'public');
    }
    assert.equal((await (await rpc('resources/read',{uri:'skill://deepbom-model-evidence/../secret'})).json()).error.code,-32602);
    assert.equal((await rpc('skills/list',{}, {'mcp-method':'tools/call'})).status,400);
    assert.equal((await (await rpc('tools/list')).json()).result.resultType,'complete');
    const opened=(await (await rpc('tools/call',{name:'deepbom_open_lineage',arguments:{}})).json()).result;
    assert.equal(opened.structuredContent.method,'auto');
    assert.equal((await rpc('unknown/method')).status,404);
    const originalFetch=ASSETS.fetch;
    ASSETS.fetch=async request=>request.url.endsWith('/SKILL.md')?new Response('tampered'):originalFetch(request);
    assert.equal((await (await rpc('resources/read',{uri:skill.uri})).json()).error.code,-32603);
    ASSETS.fetch=originalFetch;
    assert.equal((await (await rpc('skills/get',{uri:'skill://missing/SKILL.md'})).json()).error.code,-32602);
  }
} finally { await rm(output, { recursive: true, force: true }); }
console.log("Claude delivery passed: installable Skill archives, published pins and isolated local MCP plugin.");
