import {readFile,writeFile,stat} from 'node:fs/promises';
import {libraryEvidence,validateLibrarySubmission,LIBRARY_SCHEMA} from '../web/lib/library-contract.js';
export async function runLibraryCommand(argv){
 const [command,...rest]=argv,options={};for(let i=0;i<rest.length;i+=2){if(!['--evidence','--source','--output','--channel','--contributor'].includes(rest[i])||!rest[i+1]||Object.hasOwn(options,rest[i]))throw Error('Use library prepare --evidence envelope.json --source source.json --output preview.json [--channel cli] [--contributor NAME].');options[rest[i]]=rest[i+1];}
 if(command!=='prepare'||!options['--evidence']||!options['--source']||!options['--output'])throw Error('library prepare needs --evidence, --source and --output. No network submission occurs.');
 const read=async(file,limit)=>{if((await stat(file)).size>limit)throw Error('Library input exceeds its size limit.');const bytes=await readFile(file);if(bytes.length>limit)throw Error('Library input exceeds its size limit.');return JSON.parse(bytes.toString('utf8'));};
 const envelope=await read(options['--evidence'],16*1024*1024),source=await read(options['--source'],8192),p=envelope.provenance;
 const result={schema:LIBRARY_SCHEMA,source,evidence:libraryEvidence(envelope),analyzer:{version:p?.analyzer_semantic_version,bundle_sha256:p?.analyzer_bundle_content_sha256},channel:options['--channel']||'cli',contributor:options['--contributor']||'',consent:true};
 validateLibrarySubmission(result);await writeFile(options['--output'],JSON.stringify(result,null,2)+'\n',{flag:'wx'});
 process.stdout.write('Preview saved without uploading. Review the exact public fields at https://deepbom.org/request/ and explicitly submit there.\n');
}
